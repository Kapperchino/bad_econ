use super::*;
use crate::simulation::Simulation;
use burn_wgpu::CubeTensor;

pub(in crate::simulation) struct Procurement {
    buyers: CubeTensor,
}

pub(in crate::simulation) struct ProcurementReport {
    pub(in crate::simulation) scarcity_lower_bound: u128,
    pub(in crate::simulation) sampled_alternative_units: u128,
    pub(in crate::simulation) readback_bytes: u64,
}

const ALTERNATIVE_WORDS: usize = 4;

#[derive(Default)]
struct BakeryFills {
    buyers: usize,
    demand: u128,
    shipped: u128,
    margin_rejected: usize,
    margin_without_alternative: usize,
}

impl Procurement {
    pub(in crate::simulation) fn new(sim: &Simulation) -> Self {
        Self {
            buyers: sim.device.tensor(&vec![0; 6 * sim.config.actors as usize]),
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
        let supply = device.empty(4 * actors);
        let dim = CubeDim::new_1d(device.workgroup);
        closing_stock::launch(
            &device.client,
            device.count(actors),
            dim,
            sim.state.buffer_arg(),
            sim.actors.buffer_arg(),
            sim.config.commercial_launch(),
            supply.buffer_arg(),
            good as u32,
        );
        let [stock, buyers] =
            device.read_prefixes([(&supply, 4 * actors), (&self.buyers, 6 * actors)])?;
        let amounts = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let mut physical = 0u128;
        let mut available = 0u128;
        let mut sellers = Vec::new();
        for (actor, row) in stock.chunks_exact(4).enumerate() {
            physical += u128::from(amounts(row[0], row[1]));
            let sellable = amounts(row[2], row[3]);
            available += u128::from(sellable);
            if sellable > 0 {
                sellers.push(actor as u32);
            }
        }
        let mut demand = 0u128;
        let mut delivered = 0u128;
        let mut active = 0usize;
        let mut satisfied = 0usize;
        for row in buyers.chunks_exact(6) {
            let wanted = amounts(row[0], row[1]);
            let units = amounts(row[2], row[3]);
            demand += u128::from(wanted);
            delivered += u128::from(units);
            active += usize::from(wanted > 0);
            satisfied += usize::from(wanted > 0 && units >= wanted);
        }
        let missing = demand.saturating_sub(delivered);
        let mut bytes = (stock.len() + buyers.len()) * size_of::<u32>();
        let bakery_rows = if good == Good::Flour
            && sim.market_profiling("BAD_ECON_PROFILE_STAPLE_PROCUREMENT")
        {
            use crate::domain::enterprise::EnterpriseModel;
            let first = sim.config.first_firm as usize;
            let models = device.read_range(
                &sim.state,
                2 * (Field::EnterpriseModel as usize * sim.config.state_stride as usize + first),
                2 * (actors - first),
            )?;
            bytes += size_of_val(models.as_slice());
            Some(
                models
                    .chunks_exact(2)
                    .enumerate()
                    .filter_map(|(index, row)| {
                        let actor = first + index;
                        (row[0] == EnterpriseModel::Producer as u32
                            && sim.actors().kind(actor)
                                == crate::domain::ActorKind::Firm(Good::Bread))
                        .then_some(actor)
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let mut bakery = BakeryFills::default();
        if let Some(rows) = &bakery_rows {
            for &actor in rows {
                let row = &buyers[6 * actor..];
                let wanted = amounts(row[0], row[1]);
                bakery.buyers += usize::from(wanted > 0);
                bakery.demand += u128::from(wanted);
                bakery.shipped += u128::from(amounts(row[2], row[3]));
            }
        }
        let mut alternatives = 0u128;
        if missing > 0 && !sellers.is_empty() {
            let candidates = device.tensor(&sellers);
            let result = device.empty(ALTERNATIVE_WORDS * actors);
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
                dim,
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
                (&result, ALTERNATIVE_WORDS * actors),
                (&faults, CONTROL_WORDS),
            ])?;
            bytes += (choices.len() + status.len()) * size_of::<u32>();
            crate::simulation::storage::flags::FaultFlags::read(&status)?.into_result()?;
            let mut wanted = vec![0u128; actors];
            for choice in choices
                .chunks_exact(ALTERNATIVE_WORDS)
                .filter(|r| r[0] != NO_ACTOR)
            {
                wanted[choice[0] as usize] += u128::from(amounts(choice[1], choice[2]));
            }
            if let Some(rows) = &bakery_rows {
                for &actor in rows {
                    let choice = &choices[ALTERNATIVE_WORDS * actor..];
                    bakery.margin_rejected += usize::from(choice[3] > 0);
                    bakery.margin_without_alternative +=
                        usize::from(choice[3] > 0 && choice[0] == NO_ACTOR);
                }
            }
            alternatives = wanted
                .into_iter()
                .zip(stock.chunks_exact(4))
                .map(|(q, s)| q.min(u128::from(amounts(s[2], s[3]))))
                .sum();
        }
        let report = ProcurementReport {
            scarcity_lower_bound: missing.saturating_sub(physical),
            sampled_alternative_units: alternatives,
            readback_bytes: bytes as u64,
        };
        eprintln!(
            "PROCUREMENT day={} good={good:?} demand={demand} shipped={delivered} buyers={active} satisfied={satisfied} inventory={physical} sellable={available} physical_gap={} alternative_units={}",
            sim.day + 1,
            report.scarcity_lower_bound,
            report.sampled_alternative_units
        );
        if bakery_rows.is_some() {
            eprintln!(
                "STAPLE_FLOUR_FILLS day={} buyers={} requested={} shipped={} closing_probe_margin_rejected_buyers={} closing_probe_margin_rejected_without_alternative={}",
                sim.day + 1,
                bakery.buyers,
                bakery.demand,
                bakery.shipped,
                bakery.margin_rejected,
                bakery.margin_without_alternative,
            );
        }
        Ok(report)
    }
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
        let status = KernelEventStatus::load(scratch, 4 * count + buyer);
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
        let mut seller = u32::new(comptime!(NO_ACTOR as i64));
        let mut units = 0u64;
        let mut margin_rejected = false;
        if buyers[at] > buyers[at + 1] {
            let economy = EconomyView::new(state, actors, &config);
            let mut funds = enterprises::FirmPolicy::new(buyer, faults).purchasing_power(&economy);
            if !economy
                .actors
                .kind(buyer)
                .is(comptime!(ActorKind::Household))
            {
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
        let result = buyer as usize * comptime!(ALTERNATIVE_WORDS);
        results[result] = seller;
        results[result + 1] = units as u32;
        results[result + 2] = (units >> 32) as u32;
        results[result + 3] = u32::cast_from(margin_rejected);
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
