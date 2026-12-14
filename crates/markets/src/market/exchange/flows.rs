use super::{
    relationships::{Connection, portfolio},
    *,
};
use crate::market::{search::quotes::SearchLanes, work::MarketWork};
use bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE;
use bad_econ_compute::system::{Partitioning, active_walk};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::commerce::{FLOW_WORDS, HOUSEHOLD_FLOW_WORDS, PORTFOLIO_WORDS, SUPPLIER_FLOW};
use bad_econ_world::{
    commerce::portfolio_firms,
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};

const OBSERVE_RUN: u32 = 8;

pub fn age_flows(host: &EconomyHost<'_>, parameters: &EconomyParameters) {
    let config = host.config();
    let homes = config.first_firm as usize;
    let firms = config.actors as usize - homes;
    let sellers = match [Good::Grain, Good::Bread]
        .map(|good| good as u32)
        .contains(&parameters.good)
    {
        true => firms.max(homes),
        false => firms,
    };
    host.dispatch::<_, AgingInput>(
        age_supplier_flows,
        Tiling::whole(ITEMS, sellers, host.device().workgroup()),
        |_| AgingInputLaunch {
            tables: config.commercial_tables(),
            parameters: parameters.launch(),
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct AgingInput {
    tables: MarketTables,
    parameters: EconomyParameters,
}

#[system(threads)]
fn age_supplier_flows(
    mut books: Books,
    control: Control,
    mut input: Config<AgingInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    if market::is_open(&control.words) {
        let config = &books.config;
        let tables = &mut input.value.tables;
        let good = input.value.parameters.traded_good();
        let day = input.value.parameters.day;
        let home = members.item;
        if home < config.first_firm && household_good(good) {
            let at = account(config, home, good);
            let demand = load_tick_pair(&tables.commercial().portfolios, at, 1usize);
            if !equal(demand, zero()) {
                age_account(tables, at, day);
            }
        }
        let firm = config.first_firm + members.item;
        if firm < config.actors {
            age_account(tables, account(config, firm, good), day);
            SellerShortage::none().store(config, tables, firm);
        }
    }
}

#[cube]
fn age_account(tables: &mut MarketTables, at: usize, day: u32) {
    let words = &mut tables.commercial_mut().portfolios;
    let previous = words[at];
    if previous != day {
        let age = day - min(day, previous);
        for flow in 0..2usize {
            let pair = at + 1 + 2 * flow;
            let total = native(ticks(words[pair], words[pair + 1]));
            let recent = select(age >= 64, 0u64, total >> u64::cast_from(min(age, 63)));
            words[pair] = recent as u32;
            words[pair + 1] = (recent >> 32) as u32;
        }
        words[at] = day;
    }
}

#[cube]
fn household_good(good: u32) -> bool {
    good == good_word(Good::Grain) || good == good_word(Good::Bread)
}

#[cube]
fn account(config: &EconomyConfig, seller: u32, good: u32) -> usize {
    if seller < config.first_firm {
        let homes = portfolio_firms((config.actors - config.first_firm) as usize)
            * comptime!(PORTFOLIO_WORDS);
        homes
            + seller as usize * comptime!(HOUSEHOLD_FLOW_WORDS)
            + u32::cast_from(good == good_word(Good::Bread)) as usize * comptime!(FLOW_WORDS)
    } else {
        portfolio(config, seller)
            + comptime!(SUPPLIER_FLOW)
            + (good - 1) as usize * comptime!(FLOW_WORDS)
    }
}

#[cube]
fn observe(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    seller: u32,
    good: u32,
    day: u32,
    requested: &Wide,
    shipped: &Wide,
    control: &mut [u32],
) {
    if seller < config.actors && (requested.value != 0 || requested.overflow != 0) {
        let at = account(config, seller, good);
        let words = &mut tables.commercial_mut().portfolios;
        let demand = requested.onto(load_tick_pair(&*words, at, 1usize));
        let delivered = shipped.onto(load_tick_pair(&*words, at, 3usize));
        words[at] = day;
        store_tick_pair(words, at, 1usize, demand.value);
        store_tick_pair(words, at, 3usize, delivered.value);
        demand.faults.record(control);
        delivered.faults.record(control);
    }
}

pub fn finish(host: &EconomyHost<'_>, market: &MarketWork, parameters: &EconomyParameters) {
    let device = host.device();
    let tiling = || {
        Tiling::whole(ITEMS, parameters.count.max(1) as usize, device.workgroup())
            .persistent(device)
    };
    let input = || FlowInputLaunch {
        tables: host.config().commercial_tables(),
        proposals: market.work.proposals.buffer_arg(),
        scratch: market.work.scratch.buffer_arg(),
        parameters: parameters.launch(),
    };
    host.dispatch::<_, FlowInput>(remember_trades, tiling(), |_| input());
    host.dispatch::<_, FlowInput>(observe_seller_flows, tiling(), |_| input());
}

#[derive(CubeType, CubeLaunch)]
struct FlowInput {
    tables: MarketTables,
    proposals: Words,
    scratch: Words,
    parameters: EconomyParameters,
}

#[cube]
impl FlowInput {
    fn buyer(&self, slot: u32) -> u32 {
        self.scratch
            .get(SortedOrders::of(&self.parameters).buyer(slot))
    }

    fn seller(&self, buyer: u32) -> u32 {
        self.proposals
            .get(proposal_word(buyer, ProposalLayout::ACTOR))
    }

    fn accepted(&self, buyer: u32) -> bool {
        KernelEventStatus::load(
            &self.scratch,
            scratch_slot(ScratchRegion::Statuses, self.parameters.count, buyer),
        )
        .contains(comptime!(EventStatus::Accepted))
    }
}

#[system(raw)]
#[access(reads(Actor::grain_quote, Actor::price, Firm::retail_quote))]
fn remember_trades(books: Books, control: Control, input: Config<FlowInput>, space: &Partitioning) {
    let mut config = books.config;
    let mut input = input.value;
    input.parameters.refresh(&mut config);
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let orders = control.words[CONSTRUCTED_EVENTS_WORD];
    for group in active_walk(space, ceildiv(orders, width)) {
        for unit in &group {
            let slot = Members::of(space, &unit).item;
            if slot < orders && KernelFaults::load(&control.words).is_empty() {
                let buyer = input.buyer(slot);
                if buyer >= config.first_firm && buyer < config.actors {
                    let good = input.parameters.traded_good();
                    let failed = SellerShortage::load(&config, &input.tables, buyer).seller;
                    if failed != NO_ACTOR {
                        relationships::missed(
                            &config,
                            &mut input.tables,
                            buyer,
                            failed,
                            good,
                            input.parameters.day,
                        );
                    }
                    if input.accepted(buyer) {
                        let seller = input.seller(buyer);
                        let quantity = proposal_quantity(&input.proposals, buyer);
                        let terms =
                            eligibility::TradeFields::new(&books.actors, &config, seller, good);
                        let ask = Ledger::new(&books.words, &config).number_at(terms.price, seller);
                        Trade {
                            buyer,
                            peer: seller,
                            quantity,
                            value: times(quantity, ask).value,
                        }
                        .remember(
                            &config,
                            &mut input.tables,
                            &input.parameters,
                            comptime!(Connection::Supplier),
                            comptime!(SearchLanes::Single),
                        );
                    }
                }
            }
        }
    }
}

#[system(raw)]
fn observe_seller_flows(
    books: Books,
    mut control: Control,
    input: Config<FlowInput>,
    space: &Partitioning,
) {
    let mut config = books.config;
    let mut input = input.value;
    input.parameters.refresh(&mut config);
    let work = comptime!(space.levels()[0].dimensions()[0]);
    let width = comptime!(space.levels()[0].tile(work).unwrap_or(1) as u32);
    let chunks = ceildiv(control.words[CONSTRUCTED_EVENTS_WORD], width);
    for group in active_walk(space, chunks) {
        for unit in &group {
            let members = Members::of(space, &unit);
            observe_sellers(&config, &mut control.words, &mut input, &members);
        }
    }
}

#[derive(CubeType)]
struct OrderFlow {
    seller: u32,
    requested: u64,
    shipped: u64,
}

#[cube]
fn order_seller(control: &[u32], input: &FlowInput, slot: u32) -> u32 {
    let mut seller = no_actor();
    if slot < control[CONSTRUCTED_EVENTS_WORD] {
        seller = input.seller(input.buyer(slot));
    }
    seller
}

#[cube]
fn order_flow(
    config: &EconomyConfig,
    control: &mut [u32],
    input: &FlowInput,
    slot: u32,
) -> OrderFlow {
    let mut flow = OrderFlow {
        seller: no_actor(),
        requested: 0,
        shipped: 0,
    };
    if slot < control[CONSTRUCTED_EVENTS_WORD] {
        let buyer = input.buyer(slot);
        flow.seller = input.seller(buyer);
        if buyer >= config.first_firm
            && buyer < config.actors
            && flow.seller < config.actors
            && (flow.seller >= config.first_firm || household_good(input.parameters.traded_good()))
        {
            let shipped = select(
                input.accepted(buyer),
                proposal_quantity(&input.proposals, buyer),
                zero(),
            );
            let missing = SellerShortage::missing(config, &input.tables, buyer, flow.seller);
            flow.requested = native(plus(shipped, missing).record(control));
            flow.shipped = native(shipped);
        }
    }
    flow
}

#[derive(CubeType)]
struct SellerFlow {
    requested: Wide,
    shipped: Wide,
}

#[cube]
impl SellerFlow {
    fn none() -> Self {
        SellerFlow {
            requested: Wide::zero(),
            shipped: Wide::zero(),
        }
    }

    fn add(&mut self, requested: u64, shipped: u64) {
        self.requested.add(requested);
        self.shipped.add(shipped);
    }

    fn merge(&mut self, other: &SellerFlow) {
        self.requested.merge(&other.requested);
        self.shipped.merge(&other.shipped);
    }

    fn total(&self, members: &Members) -> SellerFlow {
        SellerFlow {
            requested: self.requested.total(members),
            shipped: self.shipped.total(members),
        }
    }

    fn post(
        &self,
        config: &EconomyConfig,
        control: &mut [u32],
        input: &mut FlowInput,
        seller: u32,
    ) {
        observe(
            config,
            &mut input.tables,
            seller,
            input.parameters.traded_good(),
            input.parameters.day,
            &self.requested,
            &self.shipped,
            control,
        );
    }
}

#[cube]
fn observe_sellers(
    config: &EconomyConfig,
    control: &mut [u32],
    input: &mut FlowInput,
    members: &Members,
) {
    let count = control[CONSTRUCTED_EVENTS_WORD];
    let width = members.width;
    let start = members.group * width;
    if start < count {
        let mut sellers = Shared::<[u32]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut requested = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let mut shipped = Shared::<[u64]>::new_slice(comptime!(MAX_WORKGROUP_SIZE as usize));
        let lane = members.unit;
        let flow = order_flow(config, control, &*input, start + lane);
        sellers[lane as usize] = flow.seller;
        requested[lane as usize] = flow.requested;
        shipped[lane as usize] = flow.shipped;
        sync_cube();
        let before = select(
            start > 0,
            order_seller(&*control, &*input, max(start, 1) - 1),
            NO_ACTOR,
        );
        let after = order_seller(&*control, &*input, start + width);
        let last = min(count - start, width) - 1;
        let tail = sellers[last as usize];
        let inherited = sellers[0] == before && tail == before;
        let continues = start + width < count && after == tail && !inherited;
        let previous = select(lane > 0, sellers[(max(lane, 1) - 1) as usize], before);
        let mut carry = SellerFlow::none();
        if lane <= last && flow.seller != previous {
            let mut run = SellerFlow::none();
            let mut index = lane;
            while index <= last && sellers[index as usize] == flow.seller {
                run.add(requested[index as usize], shipped[index as usize]);
                index += 1;
            }
            if continues && flow.seller == tail {
                carry.merge(&run);
            } else {
                run.post(config, control, input, flow.seller);
            }
        }
        if continues {
            let mut next = start + width;
            let mut going = true;
            while going {
                #[unroll]
                for run in 0..OBSERVE_RUN {
                    let slot = next + run * width + lane;
                    let flow = order_flow(config, control, &*input, slot);
                    if slot < count && flow.seller == tail {
                        carry.add(flow.requested, flow.shipped);
                    }
                }
                next += width * comptime!(OBSERVE_RUN);
                going = next < count && order_seller(&*control, &*input, next) == tail;
            }
            let total = carry.total(members);
            if lane == 0 {
                total.post(config, control, input, tail);
            }
        }
        sync_cube();
    }
}

#[derive(CubeType)]
struct Wide {
    value: u64,
    overflow: u32,
}

#[cube]
impl Wide {
    fn zero() -> Wide {
        Wide {
            value: 0,
            overflow: 0,
        }
    }

    fn add(&mut self, amount: u64) {
        let next = self.value + amount;
        self.overflow |= u32::cast_from(next < self.value);
        self.value = next;
    }

    fn merge(&mut self, other: &Wide) {
        self.add(other.value);
        self.overflow |= other.overflow;
    }

    fn total(&self, members: &Members) -> Wide {
        let mut tree = workgroup::WideSumTree::new(self.value, self.overflow, members);
        WorkgroupTree::reduce::<workgroup::WideSumTree>(&mut tree, members);
        let total = Wide {
            value: tree.values[0],
            overflow: tree.flags[0],
        };
        sync_cube();
        total
    }

    fn ticks(&self) -> Ticks {
        ticks(self.value as u32, (self.value >> 32) as u32)
    }

    fn onto(&self, base: Ticks) -> CheckedTicks {
        let mut sum = plus(base, self.ticks());
        if self.overflow != 0 {
            sum.faults.insert(KernelFaults::new(comptime!(
                FaultFlags::ARITHMETIC_OVERFLOW
            )));
        }
        sum
    }
}
