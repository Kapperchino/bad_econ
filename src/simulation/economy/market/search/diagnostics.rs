use super::*;
use crate::runtime::ProfileChannel;
use crate::simulation::Simulation;
use crate::simulation::storage::rows::word_layout;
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
                .tensor(&vec![0; BUYER_WORDS * sim.config.actors as usize]),
        }
    }

    pub(in crate::simulation) fn record(&self, sim: &Simulation, parameters: &EconomyParameters) {
        let device = &sim.device;
        let groups = device.count(parameters.count as usize);
        let dim = CubeDim::new_1d(device.workgroup);
        record_demand::launch(
            &device.client,
            groups.clone(),
            dim,
            sim.searches.requests.buffer_arg(),
            sim.control.buffer_arg(),
            self.buyers.buffer_arg(),
            parameters.count,
        );
        record_deliveries::launch(
            &device.client,
            groups,
            dim,
            sim.work.proposals.buffer_arg(),
            sim.work.scratch.buffer_arg(),
            sim.control.buffer_arg(),
            self.buyers.buffer_arg(),
            parameters.count,
            parameters.sort_source,
        );
    }

    pub(in crate::simulation) fn report(
        &self,
        sim: &Simulation,
        good: Good,
    ) -> anyhow::Result<ProcurementReport> {
        let device = &sim.device;
        let actors = sim.config.actors as usize;
        let supply = device.empty(STOCK_WORDS * actors);
        closing_stock::launch(
            &device.client,
            device.count(actors),
            CubeDim::new_1d(device.workgroup),
            sim.state.buffer_arg(),
            sim.actors.buffer_arg(),
            sim.config.commercial_launch(),
            supply.buffer_arg(),
            good as u32,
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
        let day = sim.day + 1;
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
        let actors = sim.config.actors as usize;
        let candidates = device.tensor(sellers);
        let result = device.empty(Alternative::WORDS * actors);
        let faults = device.tensor(&[0; CONTROL_WORDS]);
        let params = sim.parameters(
            crate::domain::Phase::ProvisionPurchase,
            crate::domain::Market::Input(good),
            0,
            actors,
        )?;
        probe_alternatives::launch(
            &device.client,
            device.count(actors),
            CubeDim::new_1d(device.workgroup),
            sim.state.buffer_arg(),
            sim.actors.buffer_arg(),
            sim.config.commercial_launch(),
            self.buyers.buffer_arg(),
            candidates.buffer_arg(),
            faults.buffer_arg(),
            result.buffer_arg(),
            params.launch(),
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
    let first = sim.config.first_firm as usize;
    let actors = sim.config.actors as usize;
    let models = sim.device.read_range(
        &sim.state,
        2 * (Field::EnterpriseModel as usize * sim.config.state_stride as usize + first),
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

#[cube(launch)]
fn record_demand(requests: &[u32], control: &[Atomic<u32>], buyers: &mut [u64], actors: u32) {
    let slot = grid_position();
    if slot < control[SEARCHES_WORD].load() as usize {
        let actor = requests[slot];
        let at = actor as usize * 3;
        let order = BuyerDemand::load(requests, actors, actor);
        buyers[at] = max(buyers[at], buyers[at + 1] + native(order.wanted));
        buyers[at + 2] = native(order.purchasing_power);
    }
}

#[cube(launch)]
fn record_deliveries(
    proposals: &[u32],
    scratch: &mut [u32],
    control: &[Atomic<u32>],
    buyers: &mut [u64],
    count: u32,
    source: u32,
) {
    let slot = grid_position() as u32;
    if slot < control[CONSTRUCTED_EVENTS_WORD].load() {
        let buyer = scratch[(source + count + slot) as usize];
        let status =
            KernelEventStatus::load(scratch, scratch_slot(ScratchRegion::Statuses, count, buyer));
        if status.contains(comptime!(EventStatus::Accepted)) {
            let at = buyer as usize * ProposalLayout::WORDS;
            let q = native(ticks(
                proposals[at + ProposalLayout::QUANTITY_LOW],
                proposals[at + ProposalLayout::QUANTITY_HIGH],
            ));
            buyers[buyer as usize * 3 + 1] += q;
        }
    }
}

#[cube(launch)]
fn closing_stock(
    state: &mut [u32],
    actors: &[u32],
    config: EconomyConfig,
    stock: &mut [u64],
    good: u32,
) {
    let id = grid_position() as u32;
    if id < config.actors {
        let economy = EconomyView::new(state, actors, &config);
        let supply = index::Supply::new(&economy, id, good);
        let raw = economy
            .ledger
            .value_at(household_production::trade_stock_field(good), id);
        stock[id as usize * 2] = select(
            household_production::supplier(&economy, id, good),
            native(raw),
            0,
        );
        stock[id as usize * 2 + 1] = select(supply.offered, native(supply.available), 0);
    }
}

#[cube(launch)]
fn probe_alternatives(
    state: &mut [u32],
    actors: &[u32],
    config: EconomyConfig,
    buyers: &[u64],
    sellers: &[u32],
    faults: &[Atomic<u32>],
    results: &mut [u32],
    parameters: EconomyParameters,
) {
    let buyer = grid_position() as u32;
    if buyer < config.actors {
        let at = buyer as usize * 3;
        let mut seller = no_actor();
        let mut units = 0u64;
        let mut margin_rejected = false;
        if buyers[at] > buyers[at + 1] {
            let economy = EconomyView::new(state, actors, &config);
            let mut funds = enterprises::FirmPolicy::new(buyer, faults).purchasing_power(&economy);
            if !economy.actors.kind(buyer).is_household() {
                funds = positive(funds, economy.ledger.value(Field::CartagePayable, buyer));
            }
            let budget = min(buyers[at + 2], native(funds));
            let missing = buyers[at] - buyers[at + 1];
            let start = ((u64::cast_from(buyer) * 2654435761u64 + u64::cast_from(parameters.day))
                % sellers.len() as u64) as u32;
            for i in 0..min(sellers.len() as u32, 32) {
                let peer = sellers[((start + i) % sellers.len() as u32) as usize];
                let request = OfferRequest {
                    buyer,
                    seller: peer,
                    trip: economy.actors.distance(buyer, peer),
                    buyer_access: BuyerLocation::new(&economy.actors, &config, buyer).access,
                    demand: BuyerDemand {
                        wanted: ticks(missing as u32, (missing >> 32) as u32),
                        purchasing_power: ticks(budget as u32, (budget >> 32) as u32),
                    },
                };
                let supply = index::Supply::new(&economy, peer, parameters.traded_good());
                let offer = request.with_supply(&economy, faults, &parameters, &supply);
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
        results[result + Alternative::SELLER] = seller;
        results[result + Alternative::UNITS] = units as u32;
        results[result + Alternative::UNITS + 1] = (units >> 32) as u32;
        results[result + Alternative::MARGIN_REJECTED] = u32::cast_from(margin_rejected);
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
    let dim = CubeDim::new_1d(device.workgroup);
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
        record_demand::launch(
            &device.client,
            device.count(1),
            dim,
            requests.buffer_arg(),
            control.buffer_arg(),
            buyers.buffer_arg(),
            1,
        );
        record_deliveries::launch(
            &device.client,
            device.count(1),
            dim,
            proposals.buffer_arg(),
            sorted.buffer_arg(),
            control.buffer_arg(),
            buyers.buffer_arg(),
            1,
            0,
        );
        assert_eq!(device.read(&buyers)?, [100, 0, shipped, 0, 300, 0]);
    }
    Ok(())
}
