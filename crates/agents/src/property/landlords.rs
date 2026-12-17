use super::lettings;
use crate::*;
use bad_econ_compute::system::Sharing;
use bad_econ_compute::{
    Device,
    storage::rows::{RecordView, word_layout},
};
use bad_econ_core::{
    schedule::{Gating, HostStage, Schedule, tiled},
    system,
    system::Config,
};
use bad_econ_domain::property::{CONSTRUCTION_WORK_PER_PLOT, REPAIR_CYCLE_DAYS};
use bad_econ_world::{
    configuration::{Configuration, market_tables},
    host::{Books, Control, EconomyHost, control, economy_config},
    service::ServiceBook,
    subsystem::{Hosted, Placed, Slot},
    tables::actor,
};

word_layout!(RentalAccountRecord {
    firm: u32 => FIRM,
    start: u32 => START,
    end: u32 => END,
});

#[system(threads)]
#[access(writes(Actor::housing_available, Actor::landlord))]
fn reset_rentals(books: Books, members: Members) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors && !books.actors.kind(row).is_household() {
        let mut ledger = Ledger::new(&books.words, config);
        ledger.set_number(Field::HousingAvailable, row, 0);
        ledger.set_number(Field::Landlord, row, 0);
    }
}

#[system(threads)]
#[access(
    reads(Actor::enterprise_status, Actor::occupied_plots, Actor::output_ticks),
    writes(
        Actor::goods_used,
        Actor::inventory,
        Actor::maintenance_days,
        Actor::produced,
        Actor::unscaled_produced,
        Actor::used
    )
)]
fn open_rentals(books: Books, mut control: Control, members: Members) {
    if members.item < books.config.rental_businesses {
        let mut economy = EconomyView::of(&books);
        RentalGroup::new(&books.config, members.item).open(&mut control.words, &mut economy.ledger);
    }
}

#[system(threads)]
#[access(writes(Actor::landlord))]
fn register_premises(books: Books, members: Members) {
    if members.group < books.config.rental_businesses {
        let mut economy = EconomyView::of(&books);
        RentalGroup::new(&books.config, members.group).register(&mut economy, &members);
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::business_opening_rent,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input_cost,
        Actor::first_input_ticks,
        Actor::second_input_ticks,
        Actor::land_plots,
        Actor::living_members,
        Actor::maintenance_days,
        Actor::maintenance_work,
        Actor::occupied_plots,
        Actor::output_ticks,
        Actor::property_region,
        Actor::demand,
        Actor::sales
    ),
    writes(
        Actor::business_closing_cash,
        Actor::business_revenue,
        Actor::cash,
        Actor::construction_days_remaining,
        Actor::construction_remaining,
        Actor::housing_available,
        Actor::operating_reserve,
        Actor::project_status,
        Actor::rent_pending,
        Actor::rental_income,
        Actor::requested_plots,
        Actor::requested_work,
        Actor::price,
        Actor::price_quote,
        Actor::reserved_plots
    )
)]
fn settle_rentals(
    books: Books,
    mut control: Control,
    input: Config<SettleInput>,
    members: Members,
) {
    if members.group < books.config.rental_businesses {
        let mut economy = EconomyView::of(&books);
        RentalGroup::new(&books.config, members.group).settle(
            &input.value,
            &mut control.words,
            &mut economy,
            &members,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct SettleInput {
    tables: MarketTables,
    rents: Words,
}

pub fn settle_rents(host: &EconomyHost<'_>) {
    let rents = lettings::collect_rents(host);
    let config = host.config();
    host.dispatch::<_, SettleInput>(
        settle_rentals,
        group_per_business(host.device(), config),
        |_| SettleInputLaunch {
            tables: config.tables(),
            rents: rents.buffer_arg(),
        },
    );
}

fn letting<C: Hosted>(context: &C) -> Gating {
    match context.world().economy.config.rental_businesses {
        0 => Gating::Skip,
        _ => Gating::Run,
    }
}

fn per_business(device: &Device, config: &Configuration) -> Tiling {
    Tiling::whole(ITEMS, config.rental_businesses as usize, device.workgroup())
}

fn group_per_business(device: &Device, config: &Configuration) -> Tiling {
    let width = device.workgroup();
    Tiling::whole(
        ITEMS,
        config.rental_businesses as usize * width as usize,
        width,
    )
}

fn businesses<C: Hosted>(
    tiling: fn(&Device, &Configuration) -> Tiling,
) -> impl Fn(&C) -> Tiling + Send + Sync + 'static {
    move |context| {
        let world = context.world();
        tiling(&world.device, &world.economy.config)
    }
}

fn per_actor(device: &Device, config: &Configuration) -> Tiling {
    Tiling::whole(ITEMS, config.actors as usize, device.workgroup())
}

pub fn schedule_rentals<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage("reset_rentals", tiled(reset_rentals, businesses(per_actor)))
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage(
            "open_rentals",
            tiled(open_rentals, businesses(per_business)),
        )
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage(
            "register_premises",
            tiled(register_premises, businesses(group_per_business)),
        )
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage(
            "let_homes",
            HostStage::launching(lettings::systems(), |context: &mut C| {
                let world = context.world();
                lettings::let_homes(&world.hosted()?, world.scenario.config().seed as u32)
            })
            .touching([
                economy_config(Sharing::Write),
                market_tables(Sharing::Read),
                control(Sharing::Write),
            ]),
        )
        .within(Phase::Observation, Slot::Main)
        .when(letting);
}

pub fn schedule_settlement<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "settle_rentals",
            HostStage::launching(
                lettings::systems().and(settle_rentals),
                |context: &mut C| {
                    settle_rents(&context.world().hosted()?);
                    Ok(())
                },
            )
            .touching([
                economy_config(Sharing::Write),
                market_tables(Sharing::Read),
                control(Sharing::Write),
            ]),
        )
        .within(Phase::AccountsDecisions, Slot::Main)
        .when(letting);
}

#[cube]
fn maintenance(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    let built = ledger.number(Field::OccupiedPlots, firm);
    let rented = ceildiv(
        ledger.number(Field::Sales, firm),
        max(ledger.number(Field::OutputTicks, firm), 1),
    );
    let plots = select(ledger.config.household_rent > 0, min(built, rented), built);
    times32(plots, ledger.number(Field::FirstInputTicks, firm))
}

#[cube]
fn upkeep_cost(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    times(
        maintenance(ledger, firm),
        firms::construction_price(ledger.config),
    )
    .record(control)
}

#[cube]
pub fn maintenance_due(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    select(
        maintenance_expired(ledger, firm),
        positive(
            maintenance(ledger, firm),
            ledger.value(Field::MaintenanceWork, firm),
        ),
        zero(),
    )
}

#[cube]
fn maintenance_expired(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger.number(Field::MaintenanceDays, firm) == 0
        && ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
}

#[cube]
pub(super) fn maintain(ledger: &mut Ledger<'_>, control: &mut [u32], firm: u32) {
    let due = maintenance_due(&*ledger, firm);
    let stock = ledger.value(Field::Construction, firm);
    let work = minimum(due, stock);
    if !equal(work, zero()) {
        ledger.use_input(control, good_word(Good::Construction), firm, stock, work);
        ledger.increase(control, Field::MaintenanceWork, firm, work);
    }
    if maintenance_expired(&*ledger, firm) && equal(work, due) {
        ledger.set_number(Field::MaintenanceDays, firm, REPAIR_CYCLE_DAYS);
        ledger.set(Field::MaintenanceWork, firm, zero());
    }
}

#[cube]
fn homes(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    times32(
        ledger.number(Field::OccupiedPlots, firm),
        ledger.number(Field::OutputTicks, firm),
    )
}

#[cube]
fn turned_away(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    positive(
        ledger.value(Field::Demand, firm),
        ledger.value(Field::Sales, firm),
    )
}

#[cube]
pub(super) fn landlord_firm(config: &EconomyConfig, group: u32) -> u32 {
    RentalGroup::new(config, group).firm
}

#[cube]
pub(super) fn rental_units(economy: &EconomyView<'_>, tenant: u32) -> u32 {
    let renter = economy.actors.kind(tenant).is_household()
        && economy.ledger.number(Field::LandPlots, tenant) == 0
        && economy.ledger.number(Field::LivingMembers, tenant) > 0;
    select(
        renter,
        crate::households::consumers(&economy.ledger, tenant),
        0,
    )
}

#[derive(CubeType)]
struct RentalGroup {
    firm: u32,
    start: u32,
    end: u32,
}

#[cube]
impl RentalGroup {
    fn new(config: &EconomyConfig, group: u32) -> Self {
        let account = RecordView::at(
            &config.rental_accounts,
            (group * comptime!(RentalAccountRecord::WORDS as u32)) as usize,
        );
        RentalGroup {
            firm: account.number(RentalAccountRecord::FIRM),
            start: account.number(RentalAccountRecord::START),
            end: account.number(RentalAccountRecord::END),
        }
    }

    fn open(&self, control: &mut [u32], ledger: &mut Ledger<'_>) {
        let firm = self.firm;
        let expired = ledger.value(Field::Housing, firm);
        ledger.use_input(control, good_word(Good::Housing), firm, expired, expired);
        let days = ledger.number(Field::MaintenanceDays, firm);
        let operating = ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating);
        let open = operating && (days > 0 || ledger.config.household_rent > 0);
        let supply = select(open, homes(&*ledger, firm), zero());
        ledger.set_number(
            Field::MaintenanceDays,
            firm,
            select(operating && days > 0, max(days, 1) - 1, days),
        );
        ledger.set(Field::Housing, firm, supply);
        ledger.increase(control, Field::Produced, firm, supply);
        ledger.increase(control, Field::UnscaledProduced, firm, supply);
    }

    fn register(&self, economy: &mut EconomyView<'_>, members: &Members) {
        let config = economy.ledger.config;
        let mut entry = self.start + members.unit;
        while entry < self.end {
            let tenant = config.rental_accounts.get(entry);
            if !economy.actors.kind(tenant).is_household() {
                economy
                    .ledger
                    .set_number(Field::Landlord, tenant, self.firm + 1);
            }
            entry += members.width;
        }
    }

    fn receipts(
        &self,
        input: &SettleInput,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        members: &Members,
    ) -> Ticks {
        let config = economy.ledger.config;
        let mut receipts = zero();
        let mut entry = self.start + members.unit;
        while entry < self.end {
            let tenant = config.rental_accounts.get(entry);
            let premises = !economy.actors.kind(tenant).is_household();
            receipts = plus(
                receipts,
                select(
                    premises,
                    economy.ledger.value(Field::RentPending, tenant),
                    zero(),
                ),
            )
            .record(control);
            if premises {
                economy.ledger.set_number(Field::RentPending, tenant, 0);
            }
            entry += members.width;
        }
        let mut cash = TickTree::new(receipts, members);
        WorkgroupTree::reduce::<TickTree>(&mut cash, members);
        cash.faults.record(control);
        let homes = input.rents.get(2 * (self.firm - config.first_firm));
        plus(cash.values[0], ticks(homes, 0)).record(control)
    }

    pub fn settle(
        &self,
        input: &SettleInput,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        members: &Members,
    ) {
        let collected = self.receipts(input, control, economy, members);
        if members.unit == 0 {
            self.close(&input.tables, control, economy, collected);
        }
    }

    fn close(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        collected: Ticks,
    ) {
        let firm = self.firm;
        economy
            .ledger
            .increase(control, Field::Cash, firm, collected);
        economy
            .ledger
            .increase(control, Field::RentalIncome, firm, collected);
        let cash = economy.ledger.value(Field::Cash, firm);
        let revenue = minus(
            economy.ledger.value(Field::RentalIncome, firm),
            economy.ledger.value(Field::BusinessOpeningRent, firm),
        );
        economy.ledger.set(Field::BusinessClosingCash, firm, cash);
        economy.ledger.set(Field::BusinessRevenue, firm, revenue);
        ServiceBook::new(
            homes(&economy.ledger, firm),
            economy.ledger.value(Field::Sales, firm),
            turned_away(&economy.ledger, firm),
        )
        .reprice(tables, &mut economy.ledger, control, firm);
        let upkeep = upkeep_cost(&economy.ledger, control, firm);
        self.develop(economy, upkeep);
        let price = firms::construction_price(economy.ledger.config);
        let reserve = plus(
            upkeep,
            times32(
                crate::firms::construction_commitment(&economy.ledger, firm),
                price,
            ),
        )
        .record(control);
        economy.ledger.set(Field::OperatingReserve, firm, reserve);
    }

    fn develop(&self, economy: &mut EconomyView<'_>, upkeep: Ticks) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let site = property::PropertySite::new(firm);
        let ledger = &economy.ledger;
        let per_plot = max(ledger.number(Field::OutputTicks, firm), 1);
        let underway = (ledger.number(Field::RequestedPlots, firm)
            + ledger.number(Field::ReservedPlots, firm))
            * per_plot;
        let turned_away = turned_away(ledger, firm).extract(LOW_WORD);
        let wanted = ceildiv(turned_away - min(turned_away, underway), per_plot);
        let price = firms::construction_price(config);
        let cost = times32(CONSTRUCTION_WORK_PER_PLOT, price);
        let committed = times32(crate::firms::construction_commitment(ledger, firm), price);
        let available = positive(positive(ledger.value(Field::Cash, firm), upkeep), committed);
        let affordable = minimum(
            bounded_product_ratio(available, ticks(1, 0), maximum(cost, ticks(1, 0))),
            ticks(wanted, 0),
        )
        .extract(LOW_WORD);
        let owner = economy.actors.owner(firm);
        let willing = enterprises::expands(&*economy, firm)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
            && equal(maintenance_due(ledger, firm), zero())
            && site.authorized(ledger, owner);
        let plots = select(willing, affordable, 0u32);
        if plots > 0 {
            let reserved = economy.ledger.number(Field::ReservedPlots, firm);
            site.extend_construction(economy, plots, plots * CONSTRUCTION_WORK_PER_PLOT);
            if comptime!(config.property == PropertyModel::Implicit) {
                economy
                    .ledger
                    .set_number(Field::ReservedPlots, firm, reserved + plots);
            }
        }
    }
}
