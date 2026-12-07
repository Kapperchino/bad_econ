use crate::simulation::DeviceEconomy;
use crate::simulation::capabilities::{Backend, PlaneWidth};
use crate::simulation::economy::*;
use crate::simulation::storage::codes::field_word;
use crate::simulation::system::{Kernel, Partitioning};
use burn_wgpu::CubeTensor;

use crate::domain::railway::{CART_BILLABLE_MINUTES_PER_UNIT_DAY, CART_MINUTES_PER_UNIT_DAY};

#[cube]
pub(in crate::simulation::economy) fn rate(config: &EconomyConfig, days: u32) -> u32 {
    days * comptime!(CART_BILLABLE_MINUTES_PER_UNIT_DAY) * config.starting_wage
}

#[cube]
pub(in crate::simulation::economy) fn trip_rate(config: &EconomyConfig, distance: u32) -> u32 {
    rate(config, ceildiv(distance, config.shipment_speed))
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct FreightPayment {
    pub account: u32,
    pub seller_rate: u32,
    pub buyer_rate: u32,
}

#[cube]
pub(in crate::simulation::economy) fn merchant_pickup(
    ledger: &Ledger<'_>,
    buyer: u32,
    seller: u32,
) -> bool {
    pricing::distributor(ledger, buyer)
        || (pricing::shop(ledger, buyer) && !pricing::distributor(ledger, seller))
}

#[cube]
impl FreightPayment {
    pub fn new(economy: &EconomyView<'_>, buyer: u32, seller: u32, distance: u32) -> Self {
        let ledger = &economy.ledger;
        let household = economy.actors.kind(buyer).is_household();
        let pickup = !household && merchant_pickup(ledger, buyer, seller);
        let delivery = !household && !pickup && pricing::distributor(ledger, seller);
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
        route: &railway::FreightRoute,
    ) -> FreightAllocation {
        let rail = route.carrier < config.railway.company_count;
        let road_due = select(
            self.account == field_word(Field::CartagePayable),
            trip_rate(config, trip),
            0,
        );
        FreightAllocation {
            buyer_rate: select(
                rail,
                select(self.buyer_rate > 0, route.fee, 0),
                self.buyer_rate + road_due,
            ),
            seller_rate: select(
                rail,
                select(self.buyer_rate > 0, 0, route.fee),
                self.seller_rate,
            ),
        }
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct FreightAllocation {
    pub buyer_rate: u32,
    pub seller_rate: u32,
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct TransportQuote {
    pub route: railway::FreightRoute,
    pub payment: FreightAllocation,
    pub road_deposit: u32,
}

#[cube]
impl TransportQuote {
    pub fn new(economy: &EconomyView<'_>, request: &railway::DeliveryRequest) -> Self {
        let config = economy.ledger.config;
        Self::on_route(economy, request, request.quote(config))
    }

    pub fn on_route(
        economy: &EconomyView<'_>,
        request: &railway::DeliveryRequest,
        route: railway::FreightRoute,
    ) -> Self {
        let config = economy.ledger.config;
        let road = FreightPayment::new(economy, request.buyer, request.seller, request.trip);
        let payment = road.allocation(request.trip, config, &route);
        TransportQuote {
            route,
            payment,
            road_deposit: road.buyer_rate,
        }
    }

    pub fn buyer_price(&self, price: u32) -> u32 {
        price + self.payment.buyer_rate
    }

    pub fn budget_price(&self, price: u32) -> u32 {
        price + max(self.road_deposit, self.payment.buyer_rate)
    }
}

#[cube]
pub(in crate::simulation::economy) fn road_price(
    config: &EconomyConfig,
    control: &mut [u32],
    quote: Ticks,
    distance: u32,
    days: u32,
) -> Ticks {
    plus(quote, ticks(select(distance > 0, rate(config, days), 0), 0)).record(control)
}

#[cube]
pub(in crate::simulation::economy) fn waiting_field(
    config: &EconomyConfig,
    good: u32,
    days: u32,
) -> u32 {
    BASE_FIELDS as u32 + (Good::COUNT as u32 + good - 1) * config.ring + days
}

#[cube]
pub(in crate::simulation::economy) fn booking_field(
    config: &EconomyConfig,
    good: u32,
    day: u32,
    days: u32,
    distance: u32,
) -> u32 {
    select(
        distance == 0,
        config.delivery_column(good - 1, (day + days) % config.ring),
        waiting_field(config, good, days),
    )
}

const FLEET_PLANE: u32 = 32;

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
    state: Box<[u32]>,
    actors: Box<[u32]>,
    drivers: Box<[u32]>,
    roster: Box<[u32]>,
    manifest: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    control: Box<[u32]>,
    day: u32,
    offset: u32,
    round: u32,
    firms: u32,
    #[cube(comptime)]
    stage: CartageStage,
    #[cube(comptime)]
    manifest_mode: Feature,
}

#[derive(CubeType)]
struct CartageTiles {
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
    manifest_mode: Feature,
}

#[cube]
impl CartageTiles {
    fn of(input: CartageInput) -> CartageTiles {
        CartageTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            drivers: Words::buffer(&input.drivers),
            roster: Words::buffer(&input.roster),
            manifest: Words::buffer(&input.manifest),
            config: EconomyConfig::of(input.config),
            tables: input.tables,
            control: input.control,
            day: input.day,
            offset: input.offset,
            round: input.round,
            firms: input.firms,
            stage: comptime!(input.stage),
            manifest_mode: comptime!(input.manifest_mode),
        }
    }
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
    state: Box<[u32]>,
    config: EconomySettings,
    drivers: Box<[u32]>,
    roster: Box<[u32]>,
    firms: u32,
}

#[derive(CubeType)]
struct AvailabilityTiles {
    state: Words,
    config: EconomyConfig,
    drivers: Words,
    roster: Words,
    firms: u32,
}

#[cube]
impl AvailabilityTiles {
    fn of(input: AvailabilityInput) -> AvailabilityTiles {
        AvailabilityTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            drivers: Words::buffer(&input.drivers),
            roster: Words::buffer(&input.roster),
            firms: input.firms,
        }
    }
}

struct AvailableCarters;

#[cube]
impl Kernel for AvailableCarters {
    type Input = AvailabilityInput;

    fn execute(input: AvailabilityInput, space: &Partitioning) {
        let mut input = AvailabilityTiles::of(input);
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
struct AssignmentInput {
    drivers: Box<[u32]>,
    roster: Box<[u32]>,
    firms: u32,
}

#[derive(CubeType)]
struct AssignmentTiles {
    drivers: Words,
    roster: Words,
    firms: u32,
}

#[cube]
impl AssignmentTiles {
    fn of(input: AssignmentInput) -> AssignmentTiles {
        AssignmentTiles {
            drivers: Words::buffer(&input.drivers),
            roster: Words::buffer(&input.roster),
            firms: input.firms,
        }
    }
}

struct AssignCarters;

#[cube]
impl Kernel for AssignCarters {
    type Input = AssignmentInput;

    fn execute(input: AssignmentInput, space: &Partitioning) {
        let mut input = AssignmentTiles::of(input);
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
    state: Box<[u32]>,
    config: EconomySettings,
    manifest: Box<[u32]>,
}

#[derive(CubeType)]
struct PickupTiles {
    state: Words,
    config: EconomyConfig,
    manifest: Words,
}

#[cube]
impl PickupTiles {
    fn of(input: PickupInput) -> PickupTiles {
        PickupTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            manifest: Words::buffer(&input.manifest),
        }
    }
}

struct IndexPickups;

#[cube]
impl Kernel for IndexPickups {
    type Input = PickupInput;

    fn execute(input: PickupInput, space: &Partitioning) {
        let mut input = PickupTiles::of(input);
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
    #[comptime] manifest_mode: Feature,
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
        && (comptime!(time_field == Field::CartageCapacity)
            || economy.ledger.number(Field::Worker, driver) != NO_ACTOR)
    {
        let deposit = economy.ledger.value(Field::DeliveryEscrow, client);
        let cash = economy.ledger.value(Field::Cash, client);
        let mut funds = plus(cash, deposit).record(control);
        let mut minutes = time - travel;
        let mut income = zero();
        let mut days = 1u32;
        let candidate_goods = match comptime!(manifest_mode) {
            Feature::Enabled => 0u32,
            Feature::Disabled => tables.ring_goods(client),
        };
        while days < config.ring
            && !equal(waiting, zero())
            && minutes >= days * comptime!(CART_MINUTES_PER_UNIT_DAY)
            && !lt(funds, ticks(rate(config, days), 0))
        {
            let effort = days * comptime!(CART_MINUTES_PER_UNIT_DAY);
            let rate = rate(config, days);
            let mut goods = match comptime!(manifest_mode) {
                Feature::Enabled => manifest.get(pickup_word(config, days, client)),
                Feature::Disabled => candidate_goods,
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
fn first_client(index: u32, offset: u32, round: u32, count: u32) -> u32 {
    (index + offset % count + round * count / 2) % count
}

#[cube]
fn haul_plane(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    manifest: &Words,
    #[comptime] manifest_mode: Feature,
    driver: u32,
    first: u32,
    count: u32,
    day: u32,
) {
    let config = economy.ledger.config;
    let lane = UNIT_POS_PLANE;
    let slots = ceildiv(config.actors, count);
    let shift = day % slots;
    let mut working = plane_broadcast(
        u32::cast_from(economy.ledger.number(Field::CartageCapacity, driver) > 0),
        0u32,
    );
    let mut base = 0u32;
    while base < slots && working == 1 {
        let client = first + ((base + lane + shift) % slots) * count;
        let eligible =
            base + lane < slots && client < config.actors && (client != driver || count == 1);
        let freight = economy
            .ledger
            .value(Field::RoadFreight, select(eligible, client, driver));
        let mut pending = plane_sum(u32::cast_from(eligible && !equal(freight, zero())) << lane);
        while pending != 0 && working == 1 {
            let next = pending.trailing_zeros();
            if lane == 0 {
                collect(
                    tables,
                    economy,
                    control,
                    manifest,
                    manifest_mode,
                    driver,
                    first + ((base + next + shift) % slots) * count,
                    day,
                    comptime!(Field::CartageCapacity),
                );
            }
            working = plane_broadcast(
                u32::cast_from(economy.ledger.number(Field::CartageCapacity, driver) > 0),
                0u32,
            );
            pending &= pending - 1;
        }
        base += FLEET_PLANE;
    }
}

#[cube]
impl Kernel for Cartage {
    type Input = CartageInput;

    fn execute(input: CartageInput, space: &Partitioning) {
        let mut input = CartageTiles::of(input);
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
                        CartageStage::Fleet | CartageStage::Household => {
                            let time_field = comptime!(match input.stage {
                                CartageStage::Fleet => Field::CartageCapacity,
                                _ => Field::Time,
                            });
                            let slots = ceildiv(input.config.actors, count);
                            let first = first_client(index, input.offset, input.round, count);
                            let mut slot = 0;
                            while slot < slots
                                && economy.ledger.number(comptime!(time_field), driver) > 0
                            {
                                let client = first + ((slot + input.day % slots) % slots) * count;
                                if client < input.config.actors && (client != driver || count == 1)
                                {
                                    collect(
                                        tables,
                                        &mut economy,
                                        &mut input.control,
                                        &input.manifest,
                                        comptime!(input.manifest_mode),
                                        driver,
                                        client,
                                        input.day,
                                        comptime!(time_field),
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
                            comptime!(input.manifest_mode),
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

pub(in crate::simulation) fn dispatch(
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
    let manifest_mode = match (
        config.ring_occupancy_mode(),
        config.actors,
        (config.ring as usize - 1) * config.actors as usize <= manifest.meta.num_elements(),
    ) {
        (Feature::Disabled, MANIFEST_ACTORS.., true) => {
            IndexPickups::launch_tiled(
                device,
                Tiling::whole(ITEMS, config.actors as usize, device.workgroup),
                |_| PickupInputLaunch {
                    state: state.buffer_arg(),
                    config: config.launch(),
                    manifest: manifest.buffer_arg(),
                },
            );
            Feature::Enabled
        }
        _ => Feature::Disabled,
    };
    if partners > 0 {
        let count = partners as usize;
        AvailableCarters::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup),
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
            Tiling::whole(ITEMS, count, device.workgroup),
            |_| AssignmentInputLaunch {
                drivers: config.cartage_accounts.buffer_arg(),
                roster: roster.buffer_arg(),
                firms: config.cartage_firms,
            },
        );
    }
    let fleet_stage = match (
        device.capabilities.backend,
        device.capabilities.plane_width(),
    ) {
        (Backend::Metal, PlaneWidth::Fixed(FLEET_PLANE)) => CartageStage::FleetPlane,
        _ => CartageStage::Fleet,
    };
    let fleet = (config.cartage_firms > 0).then_some(CartagePass {
        stage: fleet_stage,
        offset: day,
        round: 0,
        count: config.cartage_firms * fleet_stage.lanes(),
    });
    let rotation = crate::arithmetic::DrawKey {
        seed,
        day: day.into(),
        phase: Phase::ProvisionPurchase as u32,
        actor: 0,
        purpose: crate::arithmetic::DrawPurpose::CartageRotation.word(),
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
            Tiling::whole(ITEMS, count as usize, device.workgroup),
            |_| CartageInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                drivers: config.cartage_accounts.buffer_arg(),
                roster: roster.buffer_arg(),
                manifest: manifest.buffer_arg(),
                manifest_mode,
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
