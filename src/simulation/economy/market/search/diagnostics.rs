use super::*;
use crate::ledger::TickLayout;
use crate::runtime::ProfileChannel;
use crate::simulation::Simulation;
use crate::simulation::storage::rows::word_layout;
use crate::simulation::system::{Partitioning, System};
use burn_wgpu::CubeTensor;

pub(in crate::simulation) struct Procurement {
    buyers: CubeTensor,
}

pub(in crate::simulation) struct ProcurementReport {
    pub(in crate::simulation) scarcity_lower_bound: u128,
    pub(in crate::simulation) sampled_alternative_units: u128,
}

fn units(word: TickLayout) -> u128 {
    u128::from(u64::from(word))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ClosingStock {
    physical: TickLayout,
    sellable: TickLayout,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BuyerRecord {
    wanted: TickLayout,
    delivered: TickLayout,
    budget: TickLayout,
}

word_layout!(struct Alternative {
    seller: u32 => SELLER,
    units: TickLayout => UNITS,
    margin_rejected: u32 => MARGIN_REJECTED,
});

const BUYER_WORDS: usize = size_of::<BuyerRecord>() / size_of::<u32>();
const STOCK_WORDS: usize = size_of::<ClosingStock>() / size_of::<u32>();

#[derive(Default)]
struct StockTotals {
    physical: u128,
    sellable: u128,
}

impl StockTotals {
    fn add(self, stock: &ClosingStock) -> Self {
        Self {
            physical: self.physical + units(stock.physical),
            sellable: self.sellable + units(stock.sellable),
        }
    }
}

#[derive(Default)]
struct DemandTotals {
    demand: u128,
    shipped: u128,
    buyers: usize,
    satisfied: usize,
}

impl DemandTotals {
    fn add(self, record: &BuyerRecord) -> Self {
        let wanted = u64::from(record.wanted);
        let units = u64::from(record.delivered);
        Self {
            demand: self.demand + u128::from(wanted),
            shipped: self.shipped + u128::from(units),
            buyers: self.buyers + usize::from(wanted > 0),
            satisfied: self.satisfied + usize::from(wanted > 0 && units >= wanted),
        }
    }

    fn missing(&self) -> u128 {
        self.demand.saturating_sub(self.shipped)
    }
}

#[derive(Default)]
struct BakeryFills {
    buyers: usize,
    demand: u128,
    shipped: u128,
    margin_rejected: usize,
    margin_without_alternative: usize,
}

impl BakeryFills {
    fn requested(self, record: &BuyerRecord) -> Self {
        let wanted = u64::from(record.wanted);
        Self {
            buyers: self.buyers + usize::from(wanted > 0),
            demand: self.demand + u128::from(wanted),
            shipped: self.shipped + units(record.delivered),
            ..self
        }
    }

    fn probed(self, choice: &Alternative) -> Self {
        let rejected = choice.margin_rejected > 0;
        Self {
            margin_rejected: self.margin_rejected + usize::from(rejected),
            margin_without_alternative: self.margin_without_alternative
                + usize::from(rejected && choice.seller == NO_ACTOR),
            ..self
        }
    }
}

impl Procurement {
    pub(in crate::simulation) fn new(sim: &Simulation) -> Self {
        Self {
            buyers: sim
                .device
                .tensor(&vec![0; BUYER_WORDS * sim.economy.config.actors as usize]),
        }
    }

    pub(in crate::simulation) fn record(&self, sim: &Simulation, parameters: &EconomyParameters) {
        let device = &sim.device;
        let buyers = parameters.count as usize;
        RecordDemand::launch_tiled(
            device,
            Tiling::whole(ITEMS, buyers, device.workgroup),
            |_| DemandRecordInputLaunch {
                requests: sim.market.searches.requests.buffer_arg(),
                control: sim.economy.control.buffer_arg(),
                buyers: self.buyers.buffer_arg(),
                actors: parameters.count,
            },
        );
        RecordDeliveries::launch_tiled(
            device,
            Tiling::whole(ITEMS, buyers, device.workgroup),
            |_| DeliveryRecordInputLaunch {
                proposals: sim.market.work.proposals.buffer_arg(),
                scratch: sim.market.work.scratch.buffer_arg(),
                control: sim.economy.control.buffer_arg(),
                buyers: self.buyers.buffer_arg(),
                count: parameters.count,
                source: parameters.sort_source,
            },
        );
    }

    pub(in crate::simulation) fn report(
        &self,
        sim: &Simulation,
        good: Good,
    ) -> anyhow::Result<ProcurementReport> {
        let device = &sim.device;
        let actors = sim.economy.config.actors as usize;
        let supply = device.empty(STOCK_WORDS * actors);
        MeasureClosingStock::launch_tiled(
            device,
            Tiling::whole(ITEMS, actors, device.workgroup),
            |_| ClosingStockInputLaunch {
                state: sim.economy.state.buffer_arg(),
                actors: sim.economy.actors.buffer_arg(),
                config: sim.economy.config.launch(),
                tables: sim.economy.config.commercial_tables(),
                stock: supply.buffer_arg(),
                good: good as u32,
            },
        );
        let [stock_words, buyer_words] = device.read_prefixes([
            (&supply, STOCK_WORDS * actors),
            (&self.buyers, BUYER_WORDS * actors),
        ])?;
        let stock: &[ClosingStock] = bytemuck::cast_slice(&stock_words);
        let records: &[BuyerRecord] = bytemuck::cast_slice(&buyer_words);
        let stocked = stock.iter().fold(StockTotals::default(), StockTotals::add);
        let sellers = stock
            .iter()
            .enumerate()
            .filter(|(_, row)| u64::from(row.sellable) > 0)
            .map(|(actor, _)| actor as u32)
            .collect::<Vec<_>>();
        let demand = records
            .iter()
            .fold(DemandTotals::default(), DemandTotals::add);
        let missing = demand.missing();
        let bakeries = match (good, sim.profiling(ProfileChannel::StapleProcurement)) {
            (Good::Flour, true) => Some(bakery_rows(sim)?),
            _ => None,
        };
        let requested = bakeries.as_ref().map(|rows| {
            rows.iter()
                .map(|&actor| &records[actor])
                .fold(BakeryFills::default(), BakeryFills::requested)
        });
        let probes = match (missing > 0, sellers.is_empty()) {
            (true, false) => Some(self.probe_alternatives(sim, good, &sellers)?),
            _ => None,
        };
        let alternatives = probes
            .as_ref()
            .map(|choices| sampled_alternatives(choices, stock, actors))
            .unwrap_or(0);
        let bakery = requested.map(|fills| match (&probes, &bakeries) {
            (Some(choices), Some(rows)) => rows
                .iter()
                .map(|&actor| &choices[actor])
                .fold(fills, BakeryFills::probed),
            _ => fills,
        });
        let report = ProcurementReport {
            scarcity_lower_bound: missing.saturating_sub(stocked.physical),
            sampled_alternative_units: alternatives,
        };
        let day = sim.clock.day + 1;
        eprintln!(
            "PROCUREMENT day={day} good={good:?} demand={} shipped={} buyers={} satisfied={} inventory={} sellable={} physical_gap={} alternative_units={}",
            demand.demand,
            demand.shipped,
            demand.buyers,
            demand.satisfied,
            stocked.physical,
            stocked.sellable,
            report.scarcity_lower_bound,
            report.sampled_alternative_units
        );
        if let Some(fills) = &bakery {
            eprintln!(
                "STAPLE_FLOUR_FILLS day={day} buyers={} requested={} shipped={} closing_probe_margin_rejected_buyers={} closing_probe_margin_rejected_without_alternative={}",
                fills.buyers,
                fills.demand,
                fills.shipped,
                fills.margin_rejected,
                fills.margin_without_alternative,
            );
        }
        Ok(report)
    }

    fn probe_alternatives(
        &self,
        sim: &Simulation,
        good: Good,
        sellers: &[u32],
    ) -> anyhow::Result<Vec<Alternative>> {
        let device = &sim.device;
        let actors = sim.economy.config.actors as usize;
        let candidates = device.tensor(sellers);
        let result = device.empty(Alternative::WORDS * actors);
        let faults = device.tensor(&[0; CONTROL_WORDS]);
        let params = sim.parameters(
            crate::domain::Phase::ProvisionPurchase,
            crate::domain::Market::Input(good),
            0,
            actors,
        )?;
        ProbeAlternatives::launch_tiled(
            device,
            Tiling::whole(ITEMS, actors, device.workgroup),
            |_| AlternativeProbeInputLaunch {
                state: sim.economy.state.buffer_arg(),
                actors: sim.economy.actors.buffer_arg(),
                config: sim.economy.config.launch(),
                tables: sim.economy.config.commercial_tables(),
                buyers: self.buyers.buffer_arg(),
                sellers: candidates.buffer_arg(),
                faults: faults.buffer_arg(),
                results: result.buffer_arg(),
                parameters: params.launch(),
            },
        );
        let [choices, status] = device.read_prefixes([
            (&result, Alternative::WORDS * actors),
            (&faults, CONTROL_WORDS),
        ])?;
        crate::simulation::storage::flags::FaultFlags::read(&status)?.into_result()?;
        Ok(bytemuck::cast_slice(&choices).to_vec())
    }
}

fn bakery_rows(sim: &Simulation) -> anyhow::Result<Vec<usize>> {
    let first = sim.economy.config.first_firm as usize;
    let actors = sim.economy.config.actors as usize;
    let models = sim.device.read_range(
        &sim.economy.state,
        2 * (Field::EnterpriseModel as usize * sim.economy.config.state_stride as usize + first),
        2 * (actors - first),
    )?;
    Ok(models
        .chunks_exact(2)
        .enumerate()
        .filter_map(|(index, row)| {
            let actor = first + index;
            (row[0] == EnterpriseModel::Producer as u32
                && sim.actors().kind(actor) == crate::domain::ActorKind::Firm(Good::Bread))
            .then_some(actor)
        })
        .collect())
}

fn sampled_alternatives(choices: &[Alternative], stock: &[ClosingStock], actors: usize) -> u128 {
    choices
        .iter()
        .filter(|choice| choice.seller != NO_ACTOR)
        .fold(vec![0u128; actors], |mut wanted, choice| {
            wanted[choice.seller as usize] += units(choice.units);
            wanted
        })
        .into_iter()
        .zip(stock)
        .map(|(quantity, row)| quantity.min(units(row.sellable)))
        .sum()
}

#[derive(CubeType, CubeLaunch)]
struct DemandRecordInput {
    requests: Box<[u32]>,
    control: Box<[u32]>,
    buyers: Box<[u32]>,
    actors: u32,
}

#[derive(CubeType)]
struct DemandRecordTiles {
    requests: Words,
    control: Box<[u32]>,
    buyers: Words,
    actors: u32,
}

#[cube]
impl DemandRecordTiles {
    fn of(input: DemandRecordInput) -> DemandRecordTiles {
        DemandRecordTiles {
            requests: Words::buffer(&input.requests),
            control: input.control,
            buyers: Words::buffer(&input.buyers),
            actors: input.actors,
        }
    }
}

struct RecordDemand;

#[cube]
impl Kernel for RecordDemand {
    type Input = DemandRecordInput;

    fn execute(input: DemandRecordInput, space: &Partitioning) {
        let mut input = DemandRecordTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < input.control[SEARCHES_WORD] {
                    let actor = input.requests.get(slot);
                    let at = actor * 6;
                    let order = BuyerDemand::load(&input.requests, input.actors, actor);
                    let wanted = max(
                        input.buyers.wide(at),
                        input.buyers.wide(at + 2) + native(order.wanted),
                    );
                    input.buyers.set_wide(at, wanted);
                    input
                        .buyers
                        .set_wide(at + 4, native(order.purchasing_power));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct DeliveryRecordInput {
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    buyers: Box<[u32]>,
    count: u32,
    source: u32,
}

#[derive(CubeType)]
struct DeliveryRecordTiles {
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    buyers: Words,
    count: u32,
    source: u32,
}

#[cube]
impl DeliveryRecordTiles {
    fn of(input: DeliveryRecordInput) -> DeliveryRecordTiles {
        DeliveryRecordTiles {
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            buyers: Words::buffer(&input.buyers),
            count: input.count,
            source: input.source,
        }
    }
}

struct RecordDeliveries;

#[cube]
impl Kernel for RecordDeliveries {
    type Input = DeliveryRecordInput;

    fn execute(input: DeliveryRecordInput, space: &Partitioning) {
        let mut input = DeliveryRecordTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let slot = members.item;
                if slot < input.control[CONSTRUCTED_EVENTS_WORD] {
                    let buyer = input
                        .scratch
                        .get(SortedOrders::new(input.source, input.count).buyer(slot) as u32);
                    let status = KernelEventStatus::load(
                        &mut input.scratch,
                        scratch_slot(ScratchRegion::Statuses, input.count, buyer),
                    );
                    if status.contains(comptime!(EventStatus::Accepted)) {
                        let at = buyer * comptime!(ProposalLayout::WORDS as u32);
                        let q = native(ticks(
                            input
                                .proposals
                                .get(at + comptime!(ProposalLayout::QUANTITY_LOW as u32)),
                            input
                                .proposals
                                .get(at + comptime!(ProposalLayout::QUANTITY_HIGH as u32)),
                        ));
                        let delivered = buyer * 6 + 2;
                        let total = input.buyers.wide(delivered) + q;
                        input.buyers.set_wide(delivered, total);
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClosingStockInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    stock: Box<[u32]>,
    good: u32,
}

#[derive(CubeType)]
struct ClosingStockTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    stock: Words,
    good: u32,
}

#[cube]
impl ClosingStockTiles {
    fn of(input: ClosingStockInput) -> ClosingStockTiles {
        ClosingStockTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            stock: Words::buffer(&input.stock),
            good: input.good,
        }
    }
}

struct MeasureClosingStock;

#[cube]
impl Kernel for MeasureClosingStock {
    type Input = ClosingStockInput;

    fn execute(input: ClosingStockInput, space: &Partitioning) {
        let mut input = ClosingStockTiles::of(input);
        let tables = &input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let id = members.item;
                if id < input.config.actors {
                    let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                    let supply = index::Supply::new(tables, &economy, id, input.good);
                    let raw = economy
                        .ledger
                        .value_at(household_production::trade_stock_field(input.good), id);
                    let physical = select(
                        household_production::supplier(&economy, id, input.good),
                        native(raw),
                        0,
                    );
                    let sellable = select(supply.offered, native(supply.available), 0);
                    input.stock.set_wide(id * 4, physical);
                    input.stock.set_wide(id * 4 + 2, sellable);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AlternativeProbeInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    buyers: Box<[u32]>,
    sellers: Box<[u32]>,
    faults: Box<[u32]>,
    results: Box<[u32]>,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct AlternativeProbeTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    buyers: Words,
    sellers: Words,
    faults: Box<[u32]>,
    results: Words,
    parameters: EconomyParameters,
}

#[cube]
impl AlternativeProbeTiles {
    fn of(input: AlternativeProbeInput) -> AlternativeProbeTiles {
        AlternativeProbeTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            buyers: Words::buffer(&input.buyers),
            sellers: Words::buffer(&input.sellers),
            faults: input.faults,
            results: Words::buffer(&input.results),
            parameters: input.parameters,
        }
    }
}

struct ProbeAlternatives;

#[cube]
impl Kernel for ProbeAlternatives {
    type Input = AlternativeProbeInput;

    fn execute(input: AlternativeProbeInput, space: &Partitioning) {
        let mut input = AlternativeProbeTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let buyer = members.item;
                if buyer < input.config.actors {
                    let at = buyer * 6;
                    let mut seller = no_actor();
                    let mut units = 0u64;
                    let mut margin_rejected = false;
                    if input.buyers.wide(at) > input.buyers.wide(at + 2) {
                        let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                        let mut funds = enterprises::FirmPolicy::new(buyer).purchasing_power(
                            &input.tables,
                            &mut input.faults,
                            &economy,
                        );
                        if !economy.actors.kind(buyer).is_household() {
                            funds =
                                positive(funds, economy.ledger.value(Field::CartagePayable, buyer));
                        }
                        let budget = min(input.buyers.wide(at + 4), native(funds));
                        let missing = input.buyers.wide(at) - input.buyers.wide(at + 2);
                        let start = ((u64::cast_from(buyer) * 2654435761u64
                            + u64::cast_from(input.parameters.day))
                            % input.sellers.len() as u64)
                            as u32;
                        for i in 0..min(input.sellers.len() as u32, 32) {
                            let peer = input.sellers.get((start + i) % input.sellers.len() as u32);
                            let request = OfferRequest::located(
                                &economy,
                                buyer,
                                peer,
                                economy.actors.distance(buyer, peer),
                                BuyerDemand::new(
                                    ticks(missing as u32, (missing >> 32) as u32),
                                    ticks(budget as u32, (budget >> 32) as u32),
                                ),
                            );
                            let supply = index::Supply::new(
                                &input.tables,
                                &economy,
                                peer,
                                input.parameters.traded_good(),
                            );
                            let offer = request.with_supply(
                                &input.tables,
                                &economy,
                                &mut input.faults,
                                &input.parameters,
                                &supply,
                            );
                            let freight =
                                cartage::FreightPayment::new(&economy, buyer, peer, request.trip);
                            let covered = freight.seller_rate <= supply.quote;
                            margin_rejected |= covered && offer.margin_rejected;
                            let quantity = native(offer.quantity);
                            if covered
                                && offer.eligible
                                && (quantity > units || (quantity == units && peer < seller))
                            {
                                units = quantity;
                                seller = peer;
                            }
                        }
                    }
                    let result = buyer * comptime!(Alternative::WORDS as u32);
                    input
                        .results
                        .set(result + comptime!(Alternative::SELLER as u32), seller);
                    input
                        .results
                        .set(result + comptime!(Alternative::UNITS as u32), units as u32);
                    input.results.set(
                        result + comptime!((Alternative::UNITS + 1) as u32),
                        (units >> 32) as u32,
                    );
                    input.results.set(
                        result + comptime!(Alternative::MARGIN_REJECTED as u32),
                        u32::cast_from(margin_rejected),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn partial_shipments_and_retries_count_one_buyer_demand_on_gpu() -> anyhow::Result<()> {
    let device = crate::simulation::tests::device(64)?;
    let buyers = device.tensor(&[0; 6]);
    let mut counts = [0; SEARCHES_WORD + 1];
    counts[SEARCHES_WORD] = 1;
    counts[CONSTRUCTED_EVENTS_WORD] = 1;
    let control = device.tensor(&counts);
    for (wanted, quantity, status, shipped) in [
        (100, 5, EventStatus::Accepted, 5),
        (95, 95, EventStatus::Rejected, 5),
        (95, 95, EventStatus::Accepted, 100),
    ] {
        let requests = device.tensor(&[0, wanted, 0, 300, 0]);
        let mut offer = [0; ProposalLayout::WORDS];
        offer[ProposalLayout::QUANTITY_LOW] = quantity;
        let proposals = device.tensor(&offer);
        let sorted = device.tensor(&[0, 0, 0, 0, status as u32]);
        RecordDemand::launch_tiled(&device, Tiling::whole(ITEMS, 1, device.workgroup), |_| {
            DemandRecordInputLaunch {
                requests: requests.buffer_arg(),
                control: control.buffer_arg(),
                buyers: buyers.buffer_arg(),
                actors: 1,
            }
        });
        RecordDeliveries::launch_tiled(&device, Tiling::whole(ITEMS, 1, device.workgroup), |_| {
            DeliveryRecordInputLaunch {
                proposals: proposals.buffer_arg(),
                scratch: sorted.buffer_arg(),
                control: control.buffer_arg(),
                buyers: buyers.buffer_arg(),
                count: 1,
                source: 0,
            }
        });
        assert_eq!(device.read(&buyers)?, [100, 0, shipped, 0, 300, 0]);
    }
    Ok(())
}
