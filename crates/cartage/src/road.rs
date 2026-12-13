use bad_econ_compute::capabilities::{Platform, SIMDGROUP_WIDTH};
use bad_econ_core::{
    system,
    system::{Clock, Config, RowId},
};
use bad_econ_world::host::{Books, Control, EconomyHost};
use bad_econ_world::tables::{Actor, actor};
use bad_econ_world::transport::Route;
use bad_econ_world::*;
use burn_wgpu::CubeTensor;

use bad_econ_domain::railway::{CART_BILLABLE_MINUTES_PER_UNIT_DAY, CART_MINUTES_PER_UNIT_DAY};

#[cube]
pub fn rate(config: &EconomyConfig, days: u32) -> u32 {
    days * comptime!(CART_BILLABLE_MINUTES_PER_UNIT_DAY) * config.starting_wage
}

#[cube]
pub fn trip_rate(config: &EconomyConfig, distance: u32) -> u32 {
    rate(config, ceildiv(distance, config.shipment_speed))
}

#[derive(CubeType)]
pub struct FreightPayment {
    pub account: LedgerField,
    pub buyer_rate: u32,
}

#[cube]
impl FreightPayment {
    pub fn new(economy: &EconomyView<'_>, buyer: u32, distance: u32) -> Self {
        let prepaid = !economy.actors.kind(buyer).is_household();
        FreightPayment {
            account: LedgerField::either(
                prepaid,
                LedgerField::of(economy.ledger.config, Field::DeliveryEscrow),
                LedgerField::of(economy.ledger.config, Field::CartagePayable),
            ),
            buyer_rate: select(prepaid, trip_rate(economy.ledger.config, distance), 0),
        }
    }

    pub fn buyer_cost(&self, quantity: Ticks, quote: u32, control: &mut [u32]) -> Ticks {
        plus(
            times(quantity, quote).record(control),
            times(quantity, self.buyer_rate).record(control),
        )
        .record(control)
    }

    pub fn fare(config: &EconomyConfig, trip: u32, route: &Route) -> u32 {
        select(route.networked(), route.fee, trip_rate(config, trip))
    }
}

#[cube]
pub fn road_price(
    config: &EconomyConfig,
    control: &mut [u32],
    quote: Ticks,
    distance: u32,
    days: u32,
) -> Ticks {
    plus(quote, ticks(select(distance > 0, rate(config, days), 0), 0)).record(control)
}

#[cube]
pub fn waiting_field(config: &EconomyConfig, good: u32, days: u32) -> LedgerField {
    config.waiting_column(good - 1, days)
}

#[cube]
pub fn booking_field(
    config: &EconomyConfig,
    good: u32,
    day: u32,
    days: u32,
    distance: u32,
) -> LedgerField {
    LedgerField::either(
        distance == 0,
        config.delivery_column(good - 1, (day + days) % config.ring),
        waiting_field(config, good, days),
    )
}

const FLEET_PLANE: u32 = SIMDGROUP_WIDTH;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum PickupIndex {
    Manifest,
    RingGoods,
}

#[derive(CubeType, CubeLaunch)]
struct CarterRoster {
    drivers: Words,
    roster: Words,
    firms: u32,
}

#[cube]
impl CarterRoster {
    fn partners(&self) -> u32 {
        self.drivers.len() - self.firms
    }

    fn driver(&self, index: u32) -> u32 {
        self.drivers.get(index)
    }

    fn partner(&self, index: u32) -> u32 {
        self.drivers.get(self.firms + index)
    }

    fn position(&self, index: u32) -> u32 {
        self.roster.get(index)
    }

    fn set_position(&mut self, index: u32, position: u32) {
        self.roster.set(index, position);
    }

    fn assign(&mut self, position: u32, partner: u32) {
        let slot = self.partners() + position - 1;
        self.roster.set(slot, partner);
    }

    fn available(&self) -> u32 {
        self.roster.get(self.partners() - 1)
    }

    fn household(&self, index: u32) -> u32 {
        self.roster.get(self.partners() + index)
    }
}

#[derive(CubeType, CubeLaunch)]
struct PickupManifest {
    words: Words,
}

#[derive(CubeType, CubeLaunch)]
struct CartageInput {
    tables: MarketTables,
    carters: CarterRoster,
    manifest: Words,
    offset: u32,
    round: u32,
    #[cube(comptime)]
    pickups: PickupIndex,
}

#[cube]
fn pickup_word(config: &EconomyConfig, days: u32, client: u32) -> u32 {
    (days - 1) * config.actors + client
}

#[system(threads)]
#[access(reads(Actor::time, Actor::worker))]
fn find_available_carters(books: Books, mut carters: Config<CarterRoster>, members: Members) {
    let ledger = Ledger::new(&books.words, &books.config);
    let index = members.item;
    if index < carters.value.partners() {
        let partner = carters.value.partner(index);
        let available = ledger.number(Field::Time, partner) > 0
            && ledger.number(Field::Worker, partner) != NO_ACTOR;
        carters.value.set_position(index, u32::cast_from(available));
    }
}

#[system(threads)]
fn assign_carters(mut carters: Config<CarterRoster>, members: Members) {
    let index = members.item;
    if index < carters.value.partners() {
        let position = carters.value.position(index);
        let previous = select(index > 0, carters.value.position(max(index, 1) - 1), 0);
        if position > previous {
            let partner = carters.value.partner(index);
            carters.value.assign(position, partner);
        }
    }
}

#[system(over = Actor)]
#[access(reads(Actor::awaiting_cartage, cash, delivery_escrow, inventory, road_freight))]
fn index_waiting_goods(id: RowId, books: Books, mut manifest: Config<PickupManifest>) {
    let config = &books.config;
    let ledger = Ledger::new(&books.words, config);
    let client = id.row;
    let waiting = ledger.value(Field::RoadFreight, client);
    let funds = plus(
        ledger.value(Field::DeliveryEscrow, client),
        ledger.value(Field::Cash, client),
    )
    .value;
    let mut days = 1u32;
    while days < config.ring && !equal(waiting, zero()) && !lt(funds, ticks(rate(config, days), 0))
    {
        let mut goods = 0u32;
        for good in 1..Good::COUNT as u32 + 1 {
            let amount = ledger.value_at(waiting_field(config, good, days), client);
            goods |= u32::cast_from(!equal(amount, zero())) << (good - 1);
        }
        manifest
            .value
            .words
            .set(pickup_word(config, days, client), goods);
        days += 1;
    }
}

#[cube]
fn collect(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    manifest: &Words,
    #[comptime] pickups: PickupIndex,
    driver: u32,
    client: u32,
    day: u32,
    #[comptime] time_field: Field,
) {
    let config = economy.ledger.config;
    let mut waiting = economy.ledger.value(Field::RoadFreight, client);
    let time = economy.ledger.number(comptime!(time_field), driver);
    let travel = ceildiv(
        economy.actors.distance(driver, client),
        config.commute_speed,
    ) * COMMUTE_LEGS;
    if !equal(waiting, zero())
        && time > travel
        && (comptime!(time_field == Field::CrewMinutes)
            || economy.ledger.number(Field::Worker, driver) != NO_ACTOR)
    {
        let deposit = economy.ledger.value(Field::DeliveryEscrow, client);
        let cash = economy.ledger.value(Field::Cash, client);
        let mut funds = plus(cash, deposit).record(control);
        let mut minutes = time - travel;
        let mut income = zero();
        let mut days = 1u32;
        let candidate_goods = match comptime!(pickups) {
            PickupIndex::Manifest => 0u32,
            PickupIndex::RingGoods => tables.ring_goods(client),
        };
        while days < config.ring
            && !equal(waiting, zero())
            && minutes >= days * comptime!(CART_MINUTES_PER_UNIT_DAY)
            && !lt(funds, ticks(rate(config, days), 0))
        {
            let effort = days * comptime!(CART_MINUTES_PER_UNIT_DAY);
            let rate = rate(config, days);
            let mut goods = match comptime!(pickups) {
                PickupIndex::Manifest => manifest.get(pickup_word(config, days, client)),
                PickupIndex::RingGoods => candidate_goods,
            };
            while goods != 0
                && !equal(waiting, zero())
                && minutes >= effort
                && !lt(funds, ticks(rate, 0))
            {
                let good = goods.trailing_zeros() + 1;
                let field = waiting_field(config, good, days);
                let order = economy.ledger.value_at(field, client);
                if !equal(order, zero()) {
                    let affordable = minimum(divide(funds, rate), ticks(minutes / effort, 0));
                    let load = minimum(order, affordable);
                    let fee = times(load, rate).record(control);
                    let slot = config.delivery_column(good - 1, (day + days) % config.ring);
                    economy.ledger.increase_at(control, slot, client, load);
                    economy.ledger.set_at(field, client, minus(order, load));
                    waiting = minus(waiting, load);
                    minutes -= load.extract(LOW_WORD) * effort;
                    funds = minus(funds, fee);
                    income = plus(income, fee).record(control);
                }
                goods &= goods - 1;
            }
            days += 1;
        }
        if !equal(income, zero()) {
            let paid = minimum(income, deposit);
            let due = minus(income, paid);
            economy
                .ledger
                .set(Field::DeliveryEscrow, client, minus(deposit, paid));
            let payable = economy.ledger.value(Field::CartagePayable, client);
            economy
                .ledger
                .set(Field::CartagePayable, client, minus(payable, due));
            economy.ledger.set(Field::Cash, client, minus(cash, due));
            economy.ledger.set(Field::RoadFreight, client, waiting);
            economy
                .ledger
                .set_number(comptime!(time_field), driver, minutes);
            economy.ledger.increase(
                control,
                Field::CartageMinutes,
                driver,
                ticks(time - minutes, 0),
            );
            economy
                .ledger
                .increase(control, Field::FreightEscrow, driver, income);
        }
    }
}

#[cube]
fn stranded(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    manifest: &Words,
    #[comptime] pickups: PickupIndex,
    client: u32,
) -> Ticks {
    let config = economy.ledger.config;
    let funds = plus(
        economy.ledger.value(Field::DeliveryEscrow, client),
        economy.ledger.value(Field::Cash, client),
    )
    .record(control);
    let waiting = economy.ledger.value(Field::RoadFreight, client);
    let candidate_goods = match comptime!(pickups) {
        PickupIndex::Manifest => 0u32,
        PickupIndex::RingGoods => tables.ring_goods(client),
    };
    let mut effort = zero();
    let mut days = 1u32;
    while days < config.ring && !equal(waiting, zero()) && !lt(funds, ticks(rate(config, days), 0))
    {
        let mut goods = match comptime!(pickups) {
            PickupIndex::Manifest => manifest.get(pickup_word(config, days, client)),
            PickupIndex::RingGoods => candidate_goods,
        };
        while goods != 0 {
            let field = waiting_field(config, goods.trailing_zeros() + 1, days);
            let minutes = times(
                economy.ledger.value_at(field, client),
                days * comptime!(CART_MINUTES_PER_UNIT_DAY),
            )
            .record(control);
            effort = plus(effort, minutes).record(control);
            goods &= goods - 1;
        }
        days += 1;
    }
    let affordable = times(
        divide(funds, rate(config, 1)),
        comptime!(CART_MINUTES_PER_UNIT_DAY),
    )
    .record(control);
    minimum(effort, affordable)
}

#[cube]
fn haul_route(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    manifest: &Words,
    #[comptime] pickups: PickupIndex,
    driver: u32,
    first: u32,
    count: u32,
    day: u32,
) {
    let config = economy.ledger.config;
    let slots = ceildiv(config.actors, count);
    let mut uncarried = zero();
    let mut slot = 0u32;
    while slot < slots {
        let client = first + ((slot + day % slots) % slots) * count;
        if client < config.actors && (client != driver || count == 1) {
            collect(
                tables,
                economy,
                control,
                manifest,
                pickups,
                driver,
                client,
                day,
                comptime!(Field::CrewMinutes),
            );
            uncarried = plus(
                uncarried,
                stranded(tables, &*economy, control, manifest, pickups, client),
            )
            .record(control);
        }
        slot += 1;
    }
    economy
        .ledger
        .increase(control, Field::Unfilled, driver, uncarried);
}

#[cube]
fn first_client(index: u32, offset: u32, round: u32, count: u32) -> u32 {
    (index + offset % count + round * count / 2) % count
}

#[cube]
fn haul_plane(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    manifest: &Words,
    #[comptime] pickups: PickupIndex,
    driver: u32,
    first: u32,
    count: u32,
    day: u32,
) {
    let config = economy.ledger.config;
    let lane = UNIT_POS_PLANE;
    let slots = ceildiv(config.actors, count);
    let shift = day % slots;
    let mut uncarried = zero();
    let mut base = 0u32;
    while base < slots {
        let client = first + ((base + lane + shift) % slots) * count;
        let eligible =
            base + lane < slots && client < config.actors && (client != driver || count == 1);
        let freight = economy
            .ledger
            .value(Field::RoadFreight, select(eligible, client, driver));
        let mut pending = plane_sum(u32::cast_from(eligible && !equal(freight, zero())) << lane);
        while pending != 0 {
            let next = pending.trailing_zeros();
            if lane == 0 {
                let client = first + ((base + next + shift) % slots) * count;
                collect(
                    tables,
                    economy,
                    control,
                    manifest,
                    pickups,
                    driver,
                    client,
                    day,
                    comptime!(Field::CrewMinutes),
                );
                uncarried = plus(
                    uncarried,
                    stranded(tables, &*economy, control, manifest, pickups, client),
                )
                .record(control);
            }
            pending &= pending - 1;
        }
        base += FLEET_PLANE;
    }
    if lane == 0 {
        economy
            .ledger
            .increase(control, Field::Unfilled, driver, uncarried);
    }
}

#[system(threads)]
#[access(
    reads(Actor::inventory),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_minutes,
        Actor::cartage_payable,
        Actor::cash,
        Actor::crew_minutes,
        Actor::delivery_escrow,
        Actor::freight_escrow,
        Actor::road_freight,
        Actor::shipments,
        Actor::unfilled
    )
)]
fn haul_fleet_routes(
    books: Books,
    mut control: Control,
    cartage: Config<CartageInput>,
    clock: Clock,
    members: Members,
) {
    let cartage = cartage.value;
    let index = members.item;
    let count = cartage.carters.firms;
    if index < count && KernelFaults::load(&control.words).is_empty() {
        let mut economy = EconomyView::of(&books);
        haul_route(
            &cartage.tables,
            &mut economy,
            &mut control.words,
            &cartage.manifest,
            comptime!(cartage.pickups),
            cartage.carters.driver(index),
            first_client(index, cartage.offset, cartage.round, count),
            count,
            clock.day(),
        );
    }
}

#[system(threads)]
#[access(
    reads(Actor::inventory),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_minutes,
        Actor::cartage_payable,
        Actor::cash,
        Actor::crew_minutes,
        Actor::delivery_escrow,
        Actor::freight_escrow,
        Actor::road_freight,
        Actor::shipments,
        Actor::unfilled
    )
)]
fn haul_fleet_planes(
    books: Books,
    mut control: Control,
    cartage: Config<CartageInput>,
    clock: Clock,
    members: Members,
) {
    let cartage = cartage.value;
    let index = members.item / FLEET_PLANE;
    let count = cartage.carters.firms;
    if index < count && KernelFaults::load(&control.words).is_empty() {
        let mut economy = EconomyView::of(&books);
        haul_plane(
            &cartage.tables,
            &mut economy,
            &mut control.words,
            &cartage.manifest,
            comptime!(cartage.pickups),
            cartage.carters.driver(index),
            first_client(index, cartage.offset, cartage.round, count),
            count,
            clock.day(),
        );
    }
}

#[system(threads)]
#[access(
    reads(Actor::inventory, Actor::worker),
    writes(
        Actor::awaiting_cartage,
        Actor::cartage_minutes,
        Actor::cartage_payable,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::freight_escrow,
        Actor::road_freight,
        Actor::shipments,
        Actor::time
    )
)]
fn haul_household_routes(
    books: Books,
    mut control: Control,
    cartage: Config<CartageInput>,
    clock: Clock,
    members: Members,
) {
    let cartage = cartage.value;
    let index = members.item;
    let count = cartage.carters.available();
    if index < count && KernelFaults::load(&control.words).is_empty() {
        let mut economy = EconomyView::of(&books);
        let driver = cartage.carters.household(index);
        let actors = books.config.actors;
        let slots = ceildiv(actors, count);
        let first = first_client(index, cartage.offset, cartage.round, count);
        let mut slot = 0;
        while slot < slots && economy.ledger.number(Field::Time, driver) > 0 {
            let client = first + ((slot + clock.day() % slots) % slots) * count;
            if client < actors && (client != driver || count == 1) {
                collect(
                    &cartage.tables,
                    &mut economy,
                    &mut control.words,
                    &cartage.manifest,
                    comptime!(cartage.pickups),
                    driver,
                    client,
                    clock.day(),
                    comptime!(Field::Time),
                );
            }
            slot += 1;
        }
    }
}

#[system(threads)]
#[access(writes(Actor::cartage_income, Actor::cash, Actor::freight_escrow))]
fn pay_carters(
    books: Books,
    mut control: Control,
    carters: Config<CarterRoster>,
    members: Members,
) {
    let index = members.item;
    if index < carters.value.drivers.len() && KernelFaults::load(&control.words).is_empty() {
        let mut ledger = Ledger::new(&books.words, &books.config);
        let driver = carters.value.driver(index);
        let fee = ledger.value(Field::FreightEscrow, driver);
        ledger.increase(&mut control.words, Field::Cash, driver, fee);
        ledger.set(Field::CartageIncome, driver, fee);
        ledger.set_number(Field::FreightEscrow, driver, 0);
    }
}

const MANIFEST_ACTORS: u32 = 4096;

pub fn dispatch(host: &EconomyHost<'_>, seed: u64, manifest: &CubeTensor, roster: &CubeTensor) {
    let device = host.device();
    let config = host.config();
    let carriers = config.cartage_accounts.meta.num_elements() as u32;
    let partners = carriers - config.cartage_firms;
    let tiled = |count: u32| Tiling::whole(ITEMS, count as usize, device.workgroup());
    let carters = || CarterRosterLaunch {
        drivers: config.cartage_accounts.buffer_arg(),
        roster: roster.buffer_arg(),
        firms: config.cartage_firms,
    };
    let pickups = match (
        config.ring_occupancy(),
        config.actors,
        (config.ring as usize - 1) * config.actors as usize <= manifest.meta.num_elements(),
    ) {
        (RingOccupancy::Untracked, MANIFEST_ACTORS.., true) => {
            host.dispatch::<_, PickupManifest>(index_waiting_goods, tiled(config.actors), |_| {
                PickupManifestLaunch {
                    words: manifest.buffer_arg(),
                }
            });
            PickupIndex::Manifest
        }
        _ => PickupIndex::RingGoods,
    };
    if partners > 0 {
        host.dispatch::<_, CarterRoster>(find_available_carters, tiled(partners), |_| carters());
        parallel::scan(device, roster, 0, partners as usize);
        host.dispatch::<_, CarterRoster>(assign_carters, tiled(partners), |_| carters());
    }
    let cartage = |offset: u32, round: u32| CartageInputLaunch {
        tables: config.tables(),
        carters: carters(),
        manifest: manifest.buffer_arg(),
        offset,
        round,
        pickups,
    };
    match (config.cartage_firms, device.capabilities.platform) {
        (0, _) => (),
        (firms, Platform::MetalSimdgroups) => {
            host.dispatch::<_, CartageInput>(haul_fleet_planes, tiled(firms * FLEET_PLANE), |_| {
                cartage(0, 0)
            })
        }
        (firms, Platform::Metal | Platform::Wgpu) => {
            host.dispatch::<_, CartageInput>(haul_fleet_routes, tiled(firms), |_| cartage(0, 0))
        }
    }
    let rotation = bad_econ_domain::arithmetic::DrawKey {
        seed,
        day: host.core().moment.day.into(),
        phase: Phase::ProvisionPurchase as u32,
        subject: bad_econ_domain::arithmetic::DrawSubject::Market,
        purpose: bad_econ_domain::arithmetic::DrawPurpose::CartageRotation,
        index: 0,
    }
    .draw() as u32;
    (0..partners.min(2)).for_each(|round| {
        host.dispatch::<_, CartageInput>(haul_household_routes, tiled(partners), |_| {
            cartage(rotation, round)
        })
    });
    host.dispatch::<_, CarterRoster>(pay_carters, tiled(carriers), |_| carters());
}
