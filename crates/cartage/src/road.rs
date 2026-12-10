use bad_econ_compute::capabilities::{Platform, SIMDGROUP_WIDTH};
use bad_econ_compute::storage::codes::field_word;
use bad_econ_compute::system::{Kernel, Partitioning};
use bad_econ_world::buffers::DeviceEconomy;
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
    pub account: u32,
    pub seller_rate: u32,
    pub buyer_rate: u32,
}

#[cube]
impl FreightPayment {
    pub fn new(economy: &EconomyView<'_>, buyer: u32, seller: u32, distance: u32) -> Self {
        let ledger = &economy.ledger;
        let household = economy.actors.kind(buyer).is_household();
        let pickup = !household
            && (bad_econ_world::firms::distributor(ledger, buyer)
                || (bad_econ_world::firms::shop(ledger, buyer)
                    && !bad_econ_world::firms::distributor(ledger, seller)));
        let delivery = !household && !pickup && bad_econ_world::firms::distributor(ledger, seller);
        let fare = trip_rate(ledger.config, distance);
        FreightPayment {
            account: select(
                delivery || pickup,
                field_word(Field::DeliveryEscrow),
                field_word(Field::CartagePayable),
            ),
            seller_rate: select(delivery, fare, 0),
            buyer_rate: select(pickup, fare, 0),
        }
    }

    pub fn buyer_cost(&self, quantity: Ticks, quote: u32, control: &mut [u32]) -> Ticks {
        plus(
            times(quantity, quote).record(control),
            times(quantity, self.buyer_rate).record(control),
        )
        .record(control)
    }

    pub fn allocation(
        &self,
        trip: u32,
        config: &EconomyConfig,
        route: &Route,
    ) -> FreightAllocation {
        let networked = route.networked();
        let road_due = select(
            self.account == field_word(Field::CartagePayable),
            trip_rate(config, trip),
            0,
        );
        FreightAllocation {
            buyer_rate: select(
                networked,
                select(self.buyer_rate > 0, route.fee, 0),
                self.buyer_rate + road_due,
            ),
            seller_rate: select(
                networked,
                select(self.buyer_rate > 0, 0, route.fee),
                self.seller_rate,
            ),
        }
    }
}

#[derive(CubeType)]
pub struct FreightAllocation {
    pub buyer_rate: u32,
    pub seller_rate: u32,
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
pub fn waiting_field(config: &EconomyConfig, good: u32, days: u32) -> u32 {
    BASE_FIELDS as u32 + (Good::COUNT as u32 + good - 1) * config.ring + days
}

#[cube]
pub fn booking_field(config: &EconomyConfig, good: u32, day: u32, days: u32, distance: u32) -> u32 {
    select(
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

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum CartageStage {
    Fleet,
    FleetPlane,
    Household,
    Pay,
}

impl CartageStage {
    fn lanes(self) -> u32 {
        match self {
            CartageStage::FleetPlane => FLEET_PLANE,
            _ => 1,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct CartageInput {
    state: Words,
    actors: ActorTable,
    drivers: Words,
    roster: Words,
    manifest: Words,
    config: EconomyConfig,
    tables: MarketTables,
    control: Box<[u32]>,
    day: u32,
    offset: u32,
    round: u32,
    firms: u32,
    #[cube(comptime)]
    stage: CartageStage,
    #[cube(comptime)]
    pickups: PickupIndex,
}

struct Cartage;

#[derive(CubeType, Clone, Copy)]
struct CarterRoster {
    firms: u32,
    partners: u32,
}

#[cube]
impl CarterRoster {
    fn new(drivers: &Words, firms: u32) -> CarterRoster {
        CarterRoster {
            firms,
            partners: drivers.len() - firms,
        }
    }

    fn partner(&self, index: u32) -> u32 {
        self.firms + index
    }

    fn previous(&self, index: u32) -> u32 {
        max(index, 1) - 1
    }

    fn assigned(&self, position: u32) -> u32 {
        self.partners + position - 1
    }

    fn available(&self) -> u32 {
        self.partners - 1
    }

    fn household(&self, index: u32) -> u32 {
        self.partners + index
    }
}

#[cube]
fn pickup_word(config: &EconomyConfig, days: u32, client: u32) -> u32 {
    (days - 1) * config.actors + client
}

#[derive(CubeType, CubeLaunch)]
struct AvailabilityInput {
    state: Words,
    config: EconomyConfig,
    drivers: Words,
    roster: Words,
    firms: u32,
}

struct AvailableCarters;

#[cube]
impl Kernel for AvailableCarters {
    type Input = AvailabilityInput;

    fn execute(mut input: AvailabilityInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let ledger = Ledger::new(&input.state, &input.config);
                let index = members.item;
                let roster = CarterRoster::new(&input.drivers, input.firms);
                if index < roster.partners {
                    let actor = input.drivers.get(roster.partner(index));
                    let available = ledger.number(Field::Time, actor) > 0
                        && ledger.number(Field::Worker, actor) != NO_ACTOR;
                    input.roster.set(index, u32::cast_from(available));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct AssignmentInput {
    drivers: Words,
    roster: Words,
    firms: u32,
}

struct AssignCarters;

#[cube]
impl Kernel for AssignCarters {
    type Input = AssignmentInput;

    fn execute(mut input: AssignmentInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let index = members.item;
                let roster = CarterRoster::new(&input.drivers, input.firms);
                if index < roster.partners {
                    let position = input.roster.get(index);
                    let previous = select(index > 0, input.roster.get(roster.previous(index)), 0);
                    if position > previous {
                        input.roster.set(
                            roster.assigned(position),
                            input.drivers.get(roster.partner(index)),
                        );
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PickupInput {
    state: Words,
    config: EconomyConfig,
    manifest: Words,
}

struct IndexPickups;

#[cube]
impl Kernel for IndexPickups {
    type Input = PickupInput;

    fn execute(mut input: PickupInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let config = &input.config;
                let ledger = Ledger::new(&input.state, config);
                let client = members.item;
                if client < config.actors {
                    let waiting = ledger.value(Field::RoadFreight, client);
                    let funds = plus(
                        ledger.value(Field::DeliveryEscrow, client),
                        ledger.value(Field::Cash, client),
                    )
                    .value;
                    let mut days = 1u32;
                    while days < config.ring
                        && !equal(waiting, zero())
                        && !lt(funds, ticks(rate(config, days), 0))
                    {
                        let mut goods = 0u32;
                        for good in 1..Good::COUNT as u32 + 1 {
                            let amount = ledger.value_at(waiting_field(config, good, days), client);
                            goods |= u32::cast_from(!equal(amount, zero())) << (good - 1);
                        }
                        input.manifest.set(pickup_word(config, days, client), goods);
                        days += 1;
                    }
                }
            }
        }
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

#[cube]
impl Kernel for Cartage {
    type Input = CartageInput;

    fn execute(mut input: CartageInput, space: &Partitioning) {
        let tables = &input.tables;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                let index = members.item / comptime!(input.stage.lanes());
                let roster = CarterRoster::new(&input.drivers, input.firms);
                let count = match comptime!(input.stage) {
                    CartageStage::Fleet | CartageStage::FleetPlane => input.firms,
                    CartageStage::Household => input.roster.get(roster.available()),
                    CartageStage::Pay => input.drivers.len(),
                };
                if index < count && KernelFaults::load(&input.control).is_empty() {
                    let driver = match comptime!(input.stage) {
                        CartageStage::Fleet | CartageStage::FleetPlane | CartageStage::Pay => {
                            input.drivers.get(index)
                        }
                        CartageStage::Household => input.roster.get(roster.household(index)),
                    };
                    match comptime!(input.stage) {
                        CartageStage::Fleet => haul_route(
                            tables,
                            &mut economy,
                            &mut input.control,
                            &input.manifest,
                            comptime!(input.pickups),
                            driver,
                            first_client(index, input.offset, input.round, count),
                            count,
                            input.day,
                        ),
                        CartageStage::Household => {
                            let slots = ceildiv(input.config.actors, count);
                            let first = first_client(index, input.offset, input.round, count);
                            let mut slot = 0;
                            while slot < slots && economy.ledger.number(Field::Time, driver) > 0 {
                                let client = first + ((slot + input.day % slots) % slots) * count;
                                if client < input.config.actors && (client != driver || count == 1)
                                {
                                    collect(
                                        tables,
                                        &mut economy,
                                        &mut input.control,
                                        &input.manifest,
                                        comptime!(input.pickups),
                                        driver,
                                        client,
                                        input.day,
                                        comptime!(Field::Time),
                                    );
                                }
                                slot += 1;
                            }
                        }
                        CartageStage::FleetPlane => haul_plane(
                            tables,
                            &mut economy,
                            &mut input.control,
                            &input.manifest,
                            comptime!(input.pickups),
                            driver,
                            first_client(index, input.offset, input.round, count),
                            count,
                            input.day,
                        ),
                        CartageStage::Pay => {
                            let fee = economy.ledger.value(Field::FreightEscrow, driver);
                            economy
                                .ledger
                                .increase(&mut input.control, Field::Cash, driver, fee);
                            economy.ledger.set(Field::CartageIncome, driver, fee);
                            economy.ledger.set_number(Field::FreightEscrow, driver, 0);
                        }
                    }
                }
            }
        }
    }
}

const MANIFEST_ACTORS: u32 = 4096;

struct CartagePass {
    stage: CartageStage,
    offset: u32,
    round: u32,
    count: u32,
}

pub fn dispatch(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    control: &CubeTensor,
    day: u32,
    seed: u64,
    manifest: &CubeTensor,
    roster: &CubeTensor,
) {
    let carriers = config.cartage_accounts.meta.num_elements() as u32;
    let partners = carriers - config.cartage_firms;
    let pickups = match (
        config.ring_occupancy(),
        config.actors,
        (config.ring as usize - 1) * config.actors as usize <= manifest.meta.num_elements(),
    ) {
        (RingOccupancy::Untracked, MANIFEST_ACTORS.., true) => {
            IndexPickups::launch_tiled(
                device,
                Tiling::whole(ITEMS, config.actors as usize, device.workgroup()),
                |_| PickupInputLaunch {
                    state: state.buffer_arg(),
                    config: config.launch(),
                    manifest: manifest.buffer_arg(),
                },
            );
            PickupIndex::Manifest
        }
        _ => PickupIndex::RingGoods,
    };
    if partners > 0 {
        let count = partners as usize;
        AvailableCarters::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup()),
            |_| AvailabilityInputLaunch {
                state: state.buffer_arg(),
                config: config.launch(),
                drivers: config.cartage_accounts.buffer_arg(),
                roster: roster.buffer_arg(),
                firms: config.cartage_firms,
            },
        );
        parallel::scan(device, roster, 0, count);
        AssignCarters::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup()),
            |_| AssignmentInputLaunch {
                drivers: config.cartage_accounts.buffer_arg(),
                roster: roster.buffer_arg(),
                firms: config.cartage_firms,
            },
        );
    }
    let fleet_stage = match device.capabilities.platform {
        Platform::MetalSimdgroups => CartageStage::FleetPlane,
        Platform::Metal | Platform::Wgpu => CartageStage::Fleet,
    };
    let fleet = (config.cartage_firms > 0).then_some(CartagePass {
        stage: fleet_stage,
        offset: 0,
        round: 0,
        count: config.cartage_firms * fleet_stage.lanes(),
    });
    let rotation = bad_econ_domain::arithmetic::DrawKey {
        seed,
        day: day.into(),
        phase: Phase::ProvisionPurchase as u32,
        subject: bad_econ_domain::arithmetic::DrawSubject::Market,
        purpose: bad_econ_domain::arithmetic::DrawPurpose::CartageRotation,
        index: 0,
    }
    .draw() as u32;
    let households = (0..partners.min(2)).map(|round| CartagePass {
        stage: CartageStage::Household,
        offset: rotation,
        round,
        count: partners,
    });
    let pay = CartagePass {
        stage: CartageStage::Pay,
        offset: 0,
        round: 0,
        count: carriers,
    };
    for CartagePass {
        stage,
        offset,
        round,
        count,
    } in fleet
        .into_iter()
        .chain(households)
        .chain(std::iter::once(pay))
    {
        Cartage::launch_tiled(
            device,
            Tiling::whole(ITEMS, count as usize, device.workgroup()),
            |_| CartageInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                drivers: config.cartage_accounts.buffer_arg(),
                roster: roster.buffer_arg(),
                manifest: manifest.buffer_arg(),
                pickups,
                config: config.launch(),
                tables: config.tables(),
                control: control.buffer_arg(),
                day,
                offset,
                round,
                firms: config.cartage_firms,
                stage,
            },
        );
    }
}
