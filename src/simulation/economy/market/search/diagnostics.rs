use super::*;
use crate::runtime::ProfileChannel;
use crate::simulation::Simulation;
use crate::simulation::economy::settlement::SortedOrders;
use crate::simulation::storage::rows::word_layout;
use crate::simulation::system::System;
use burn_wgpu::CubeTensor;

pub(in crate::simulation) struct Procurement {
    buyers: CubeTensor,
}

pub(in crate::simulation) struct ProcurementReport {
    pub(in crate::simulation) scarcity_lower_bound: u128,
    pub(in crate::simulation) sampled_alternative_units: u128,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct WideWord {
    low: u32,
    high: u32,
}

impl WideWord {
    fn value(self) -> u64 {
        u64::from(self.low) | (u64::from(self.high) << 32)
    }

    fn units(self) -> u128 {
        u128::from(self.value())
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ClosingStock {
    physical: WideWord,
    sellable: WideWord,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BuyerRecord {
    wanted: WideWord,
    delivered: WideWord,
    budget: WideWord,
}

word_layout!(struct Alternative {
    seller: u32 => SELLER,
    units: WideWord => UNITS,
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
            physical: self.physical + stock.physical.units(),
            sellable: self.sellable + stock.sellable.units(),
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
        let wanted = record.wanted.value();
        let units = record.delivered.value();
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
        let wanted = record.wanted.value();
        Self {
            buyers: self.buyers + usize::from(wanted > 0),
            demand: self.demand + u128::from(wanted),
            shipped: self.shipped + record.delivered.units(),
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

struct ProcurementLine<'a> {
    day: u64,
    good: Good,
    demand: &'a DemandTotals,
    stock: &'a StockTotals,
    report: &'a ProcurementReport,
}

impl std::fmt::Display for ProcurementLine<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "PROCUREMENT day={} good={:?} demand={} shipped={} buyers={} satisfied={} inventory={} sellable={} physical_gap={} alternative_units={}",
            self.day,
            self.good,
            self.demand.demand,
            self.demand.shipped,
            self.demand.buyers,
            self.demand.satisfied,
            self.stock.physical,
            self.stock.sellable,
            self.report.scarcity_lower_bound,
            self.report.sampled_alternative_units
        )
    }
}

struct StapleFlourFills<'a> {
    day: u64,
    fills: &'a BakeryFills,
}

impl std::fmt::Display for StapleFlourFills<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "STAPLE_FLOUR_FILLS day={} buyers={} requested={} shipped={} closing_probe_margin_rejected_buyers={} closing_probe_margin_rejected_without_alternative={}",
            self.day,
            self.fills.buyers,
            self.fills.demand,
            self.fills.shipped,
            self.fills.margin_rejected,
            self.fills.margin_without_alternative,
        )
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
        RecordDemand::launch_elements(
            device,
            buyers,
            DemandRecordInputLaunch {
                requests: sim.market.searches.requests.buffer_arg(),
                control: sim.economy.control.buffer_arg(),
                buyers: self.buyers.buffer_arg(),
                actors: parameters.count,
            },
        );
        RecordDeliveries::launch_elements(
            device,
            buyers,
            DeliveryRecordInputLaunch {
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
        MeasureClosingStock::launch_elements(
            device,
            actors,
            ClosingStockInputLaunch {
                state: sim.economy.state.buffer_arg(),
                actors: sim.economy.actors.buffer_arg(),
                config: sim.economy.config.commercial_launch(),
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
            .filter(|(_, row)| row.sellable.value() > 0)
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
            "{}",
            ProcurementLine {
                day,
                good,
                demand: &demand,
                stock: &stocked,
                report: &report,
            }
        );
        if let Some(fills) = &bakery {
            eprintln!("{}", StapleFlourFills { day, fills });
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
        ProbeAlternatives::launch_elements(
            device,
            actors,
            AlternativeProbeInputLaunch {
                state: sim.economy.state.buffer_arg(),
                actors: sim.economy.actors.buffer_arg(),
                config: sim.economy.config.commercial_launch(),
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
    use crate::domain::enterprise::EnterpriseModel;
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
            wanted[choice.seller as usize] += choice.units.units();
            wanted
        })
        .into_iter()
        .zip(stock)
        .map(|(quantity, row)| quantity.min(row.sellable.units()))
        .sum()
}

#[derive(CubeType, CubeLaunch)]
struct DemandRecordInput {
    requests: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    buyers: Box<[u64]>,
    actors: u32,
}

struct RecordDemand;

#[cube]
impl Kernel for RecordDemand {
    type Input = DemandRecordInput;

    fn execute(mut input: DemandRecordInput) {
        let slot = grid_position();
        if slot < input.control[SEARCHES_WORD].load() as usize {
            let actor = input.requests[slot];
            let at = actor as usize * 3;
            let order = BuyerDemand::load(&input.requests, input.actors, actor);
            input.buyers[at] = max(
                input.buyers[at],
                input.buyers[at + 1] + native(order.wanted),
            );
            input.buyers[at + 2] = native(order.purchasing_power);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct DeliveryRecordInput {
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    buyers: Box<[u64]>,
    count: u32,
    source: u32,
}

struct RecordDeliveries;

#[cube]
impl Kernel for RecordDeliveries {
    type Input = DeliveryRecordInput;

    fn execute(mut input: DeliveryRecordInput) {
        let slot = grid_position() as u32;
        if slot < input.control[CONSTRUCTED_EVENTS_WORD].load() {
            let buyer = input.scratch[SortedOrders::new(input.source, input.count).buyer(slot)];
            let status = KernelEventStatus::load(
                &mut input.scratch,
                scratch_slot(ScratchRegion::Statuses, input.count, buyer),
            );
            if status.contains(comptime!(EventStatus::Accepted)) {
                let at = buyer as usize * ProposalLayout::WORDS;
                let q = native(ticks(
                    input.proposals[at + ProposalLayout::QUANTITY_LOW],
                    input.proposals[at + ProposalLayout::QUANTITY_HIGH],
                ));
                input.buyers[buyer as usize * 3 + 1] += q;
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClosingStockInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    stock: Box<[u64]>,
    good: u32,
}

struct MeasureClosingStock;

#[cube]
impl Kernel for MeasureClosingStock {
    type Input = ClosingStockInput;

    fn execute(mut input: ClosingStockInput) {
        let id = grid_position() as u32;
        if id < input.config.actors {
            let economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
            let supply = index::Supply::new(&economy, id, input.good);
            let raw = economy
                .ledger
                .value_at(household_production::trade_stock_field(input.good), id);
            input.stock[id as usize * 2] = select(
                household_production::supplier(&economy, id, input.good),
                native(raw),
                0,
            );
            input.stock[id as usize * 2 + 1] = select(supply.offered, native(supply.available), 0);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct AlternativeProbeInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    buyers: Box<[u64]>,
    sellers: Box<[u32]>,
    faults: Box<[Atomic<u32>]>,
    results: Box<[u32]>,
    parameters: EconomyParameters,
}

struct ProbeAlternatives;

#[cube]
impl Kernel for ProbeAlternatives {
    type Input = AlternativeProbeInput;

    fn execute(mut input: AlternativeProbeInput) {
        let buyer = grid_position() as u32;
        if buyer < input.config.actors {
            let at = buyer as usize * 3;
            let mut seller = no_actor();
            let mut units = 0u64;
            let mut margin_rejected = false;
            if input.buyers[at] > input.buyers[at + 1] {
                let economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
                let mut funds =
                    enterprises::FirmPolicy::new(buyer, &input.faults).purchasing_power(&economy);
                if !economy.actors.kind(buyer).is_household() {
                    funds = positive(funds, economy.ledger.value(Field::CartagePayable, buyer));
                }
                let budget = min(input.buyers[at + 2], native(funds));
                let missing = input.buyers[at] - input.buyers[at + 1];
                let start = ((u64::cast_from(buyer) * 2654435761u64
                    + u64::cast_from(input.parameters.day))
                    % input.sellers.len() as u64) as u32;
                for i in 0..min(input.sellers.len() as u32, 32) {
                    let peer = input.sellers[((start + i) % input.sellers.len() as u32) as usize];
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
                    let supply = index::Supply::new(&economy, peer, input.parameters.traded_good());
                    let offer =
                        request.with_supply(&economy, &input.faults, &input.parameters, &supply);
                    let freight = cartage::FreightPayment::new(&economy, buyer, peer, request.trip);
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
            let result = buyer as usize * comptime!(Alternative::WORDS);
            input.results[result + Alternative::SELLER] = seller;
            input.results[result + Alternative::UNITS] = units as u32;
            input.results[result + Alternative::UNITS + 1] = (units >> 32) as u32;
            input.results[result + Alternative::MARGIN_REJECTED] = u32::cast_from(margin_rejected);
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
        RecordDemand::launch_elements(
            &device,
            1,
            DemandRecordInputLaunch {
                requests: requests.buffer_arg(),
                control: control.buffer_arg(),
                buyers: buyers.buffer_arg(),
                actors: 1,
            },
        );
        RecordDeliveries::launch_elements(
            &device,
            1,
            DeliveryRecordInputLaunch {
                proposals: proposals.buffer_arg(),
                scratch: sorted.buffer_arg(),
                control: control.buffer_arg(),
                buyers: buyers.buffer_arg(),
                count: 1,
                source: 0,
            },
        );
        assert_eq!(device.read(&buyers)?, [100, 0, shipped, 0, 300, 0]);
    }
    Ok(())
}
