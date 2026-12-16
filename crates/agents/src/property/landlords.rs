use crate::*;
use bad_econ_compute::{
    Device,
    storage::rows::{RecordView, word_layout},
};
use bad_econ_core::{
    schedule::{Gating, Schedule, tiled},
    system,
    system::{Config, Constant, Res},
};
use bad_econ_domain::{
    landlords::{EXPANSION_OCCUPANCY_PERCENT, MAINTENANCE_DAYS},
    property::CONSTRUCTION_WORK_PER_PLOT,
};
use bad_econ_world::{
    configuration::{Configuration, MarketTables},
    host::{Books, Control},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, actor},
};

word_layout!(RentalAccountRecord {
    firm: u32 => FIRM,
    start: u32 => START,
    end: u32 => END,
});

#[derive(CubeType, CubeLaunch)]
struct RentalScan {
    #[cube(comptime)]
    mode: parallel::ScanMode,
}

impl Constant for RentalScan {}

#[system(over = Actor)]
#[access(writes(housing_available, landlord))]
fn reset_rentals(mut row: ActorRow) {
    row.set_housing_available(zero());
    row.set_landlord(zero());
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
#[access(
    reads(
        Actor::cash,
        Actor::first_input_cost,
        Actor::input_ticks,
        Actor::land_plots,
        Actor::living_members,
        Actor::occupied_plots,
        Actor::output_ticks
    ),
    writes(
        Actor::goods_used,
        Actor::housing_available,
        Actor::inventory,
        Actor::landlord,
        Actor::price,
        Actor::sales,
        Actor::used
    )
)]
fn allocate_rentals(
    books: Books,
    tables: Res<MarketTables>,
    mut control: Control,
    scan: Config<RentalScan>,
    members: Members,
) {
    if members.group < books.config.rental_businesses {
        let mut economy = EconomyView::of(&books);
        RentalGroup::new(&books.config, members.group).allocate(
            tables.get(),
            &mut control.words,
            &mut economy,
            comptime!(scan.value.mode),
            &members,
        );
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::business_opening_rent,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input_cost,
        Actor::input_ticks,
        Actor::land_plots,
        Actor::living_members,
        Actor::maintenance_days,
        Actor::maintenance_work,
        Actor::occupied_plots,
        Actor::output_ticks,
        Actor::property_region
    ),
    writes(
        Actor::business_closing_cash,
        Actor::business_revenue,
        Actor::cash,
        Actor::construction_days_remaining,
        Actor::construction_remaining,
        Actor::demand,
        Actor::housing_available,
        Actor::operating_reserve,
        Actor::project_status,
        Actor::rent_pending,
        Actor::rental_income,
        Actor::requested_plots,
        Actor::requested_work,
        Actor::reserved_plots,
        Actor::sales,
        Actor::unfilled
    )
)]
fn settle_rentals(books: Books, tables: Res<MarketTables>, mut control: Control, members: Members) {
    if members.group < books.config.rental_businesses {
        let mut economy = EconomyView::of(&books);
        RentalGroup::new(&books.config, members.group).settle(
            tables.get(),
            &mut control.words,
            &mut economy,
            &members,
        );
    }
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

pub fn schedule_rentals<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .config::<RentalScan>(|context: &mut C| {
            Ok(RentalScanLaunch {
                mode: parallel::ScanMode::new(&context.world().device),
            })
        })
        .stage("reset_rentals", reset_rentals)
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage(
            "open_rentals",
            tiled(open_rentals, businesses(per_business)),
        )
        .within(Phase::Observation, Slot::Main)
        .when(letting)
        .stage(
            "allocate_rentals",
            tiled(allocate_rentals, businesses(group_per_business)),
        )
        .within(Phase::Observation, Slot::Main)
        .when(letting);
}

pub fn schedule_settlement<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage(
            "settle_rentals",
            tiled(settle_rentals, businesses(group_per_business)),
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
    times32(plots, ledger.number(Field::InputTicks, firm))
}

#[cube]
fn upkeep_cost(
    tables: &MarketTables,
    ledger: &Ledger<'_>,
    control: &mut [u32],
    firm: u32,
) -> Ticks {
    times(maintenance(ledger, firm), firms::construction_price(tables)).record(control)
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
        ledger.set_number(Field::MaintenanceDays, firm, MAINTENANCE_DAYS);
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
fn rental_units(economy: &EconomyView<'_>, tenant: u32) -> u32 {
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
struct RentalReceipts {
    cash: Ticks,
    households: u32,
    served: u32,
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

    fn allocate(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        #[comptime] scan: parallel::ScanMode,
        members: &Members,
    ) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let start = self.start;
        let end = self.end;
        let supply = economy.ledger.value(Field::Housing, firm);
        let mut households = 0u32;
        let mut offset = start;
        while offset < end {
            let entry = offset + members.unit;
            let mut tenant = 0u32;
            let mut units = 0u32;
            if entry < end {
                tenant = config.rental_accounts.get(entry);
                units = rental_units(&*economy, tenant);
            }
            let prefix = parallel::scan_prefix(units, scan, members);
            let preceding = households + prefix.inclusive - units;
            let housed =
                minimum(ticks(units, 0), positive(supply, ticks(preceding, 0))).extract(LOW_WORD);
            if entry < end {
                economy
                    .ledger
                    .set_number(Field::HousingAvailable, tenant, housed);
                economy.ledger.set_number(Field::Landlord, tenant, firm + 1);
            }
            households += prefix.total;
            offset += members.width;
            sync_cube();
        }
        sync_cube();
        if members.unit == 0 {
            let occupied = minimum(supply, ticks(households, 0));
            economy.ledger.set(Field::Sales, firm, occupied);
            self.post_rent(
                tables,
                control,
                &mut economy.ledger,
                occupied.extract(LOW_WORD),
            );
            economy
                .ledger
                .use_input(control, good_word(Good::Housing), firm, supply, occupied);
        }
    }

    fn post_rent(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        ledger: &mut Ledger<'_>,
        units: u32,
    ) {
        let firm = self.firm;
        let config = ledger.config;
        let mut quote = config.household_rent;
        if units > 0 && quote > 0 {
            let cycle = upkeep_cost(tables, &*ledger, control, firm);
            let daily = CheckedTicks::ceiling_ratio(cycle, 1, MAINTENANCE_DAYS).record(control);
            let unfunded = positive(cycle, ledger.value(Field::Cash, firm));
            let to_collect = minimum(daily, unfunded);
            let per_unit = CheckedTicks::ceiling_ratio(to_collect, 1, units).record(control);
            let bounded = minimum(per_unit, ticks(config.maximum_price, 0));
            quote = max(quote, bounded.extract(LOW_WORD));
        }
        ledger.set_number(
            Field::Price,
            firm,
            min(max(quote, config.minimum_price), config.maximum_price),
        );
    }

    fn receipts(
        &self,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        members: &Members,
    ) -> RentalReceipts {
        let config = economy.ledger.config;
        let start = self.start;
        let end = self.end;
        let mut receipts = zero();
        let mut households = 0u32;
        let mut served = 0u32;
        let mut entry = start + members.unit;
        while entry < end {
            let tenant = config.rental_accounts.get(entry);
            receipts =
                plus(receipts, economy.ledger.value(Field::RentPending, tenant)).record(control);
            economy.ledger.set_number(Field::RentPending, tenant, 0);
            let occupants = rental_units(&*economy, tenant);
            let allocated = economy.ledger.number(Field::HousingAvailable, tenant);
            households += occupants;
            served += allocated;
            economy
                .ledger
                .set_number(Field::HousingAvailable, tenant, min(occupants, allocated));
            entry += members.width;
        }
        let mut cash = TickTree::new(receipts, members);
        WorkgroupTree::reduce::<TickTree>(&mut cash, members);
        cash.faults.record(control);
        RentalReceipts {
            cash: cash.values[0],
            households: parallel::reduce::<u32>(households, comptime!(Reduction::Sum), members),
            served: parallel::reduce::<u32>(served, comptime!(Reduction::Sum), members),
        }
    }

    pub fn settle(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        members: &Members,
    ) {
        let collected = self.receipts(control, economy, members);
        if members.unit == 0 {
            self.close(tables, control, economy, collected);
        }
    }

    fn close(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        collected: RentalReceipts,
    ) {
        let firm = self.firm;
        economy
            .ledger
            .increase(control, Field::Cash, firm, collected.cash);
        economy
            .ledger
            .increase(control, Field::RentalIncome, firm, collected.cash);
        let cash = economy.ledger.value(Field::Cash, firm);
        let revenue = minus(
            economy.ledger.value(Field::RentalIncome, firm),
            economy.ledger.value(Field::BusinessOpeningRent, firm),
        );
        economy.ledger.set(Field::BusinessClosingCash, firm, cash);
        economy.ledger.set(Field::BusinessRevenue, firm, revenue);
        economy
            .ledger
            .set_number(Field::Sales, firm, collected.served);
        economy
            .ledger
            .set_number(Field::Demand, firm, collected.households);
        economy.ledger.set_number(
            Field::Unfilled,
            firm,
            collected.households - min(collected.households, collected.served),
        );
        let upkeep = upkeep_cost(tables, &economy.ledger, control, firm);
        self.develop(tables, economy, collected.households, upkeep);
        let project = ticks(
            crate::firms::construction_commitment(&economy.ledger, firm),
            0,
        );
        let interested = enterprises::expands(&*economy, firm);
        let planned = select(
            interested && self.expansion_demand(&economy.ledger, collected.households),
            maximum(project, ticks(CONSTRUCTION_WORK_PER_PLOT, 0)),
            project,
        );
        let reserve = plus(
            upkeep,
            times(planned, firms::construction_price(tables)).record(control),
        )
        .record(control);
        economy.ledger.set(Field::OperatingReserve, firm, reserve);
    }

    fn expansion_demand(&self, ledger: &Ledger<'_>, demand: u32) -> bool {
        !lt(
            divide(times32(demand, 100), EXPANSION_OCCUPANCY_PERCENT),
            maximum(homes(ledger, self.firm), ticks(1, 0)),
        )
    }

    fn develop(
        &self,
        tables: &MarketTables,
        economy: &mut EconomyView<'_>,
        demand: u32,
        upkeep: Ticks,
    ) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let site = property::PropertySite::new(firm);
        let ready = !site.has_construction_project(&economy.ledger);
        let cost = times32(
            CONSTRUCTION_WORK_PER_PLOT,
            firms::construction_price(tables),
        );
        let available = positive(economy.ledger.value(Field::Cash, firm), upkeep);
        let owner = economy.actors.owner(firm);
        let interested = enterprises::expands(&*economy, firm);
        let operating = economy
            .ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating);
        if ready
            && operating
            && interested
            && equal(maintenance_due(&economy.ledger, firm), zero())
            && self.expansion_demand(&economy.ledger, demand)
            && !lt(available, cost)
            && site.authorized(&economy.ledger, owner)
        {
            site.request_construction(economy);
            if comptime!(config.property == PropertyModel::Implicit) {
                economy.ledger.set_number(Field::ReservedPlots, firm, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffers::DeviceEconomy;
    use anyhow::Result;
    use bad_econ_compute::{
        gpu::control::ControlBuffer,
        storage::layout::{decode, encode},
        testing::device,
    };
    use bad_econ_core::{
        schedule::{StageLaunch, StageTiling},
        system::ConfigId,
    };
    use bad_econ_domain::{
        Experiment, Scenario, enterprise::ExpansionPolicy, landlords::RentalRegistry,
    };
    use bad_econ_world::host::EconomyHost;
    use burn_wgpu::CubeTensor;

    fn assign_rentals(host: &EconomyHost<'_>) {
        let (device, config) = (host.device(), host.config());
        host.run(reset_rentals);
        host.run_tiled(open_rentals, per_business(device, config));
        host.launch_stage(StageLaunch {
            systems: &[host.core().instance(allocate_rentals)],
            configs: vec![
                ConfigId::argument::<RentalScan>(RentalScanLaunch {
                    mode: parallel::ScanMode::new(device),
                }),
                ConfigId::argument::<MarketTables>(config.tables()),
            ],
            tiling: StageTiling::Stated(group_per_business(device, config)),
        });
    }

    fn collect_rents(host: &EconomyHost<'_>) {
        host.supply::<_, MarketTables>(
            settle_rentals,
            group_per_business(host.device(), host.config()),
            host.config().tables(),
        );
    }

    #[test]
    fn rental_batches_preserve_tenant_priority_wide_payments_and_overflow_on_gpu() -> Result<()> {
        let mut policy = Scenario::industrial(1031, 42, Experiment::Concentrated)?
            .config()
            .clone();
        policy.expansion = ExpansionPolicy {
            small_business_per_mille: bad_econ_domain::PerMille::ZERO,
            industrial_per_mille: bad_econ_domain::PerMille::ZERO,
        };
        let scenario = Scenario::new(policy)?;
        let mut initial = scenario.initial()?;
        let rentals = RentalRegistry::new(&scenario, &initial);
        assert!(!rentals.accounts.is_empty());
        let account = &rentals.accounts[0];
        let firm = account.landlord;
        let tenants = account
            .tenants
            .iter()
            .copied()
            .filter(|&tenant| initial.actors.kind(tenant).is_household())
            .collect::<Vec<_>>();
        for &tenant in &tenants {
            initial.set(Field::LandPlots, tenant, u64::from(tenant % 3 == 0));
            initial.set(Field::LivingMembers, tenant, u64::from(tenant % 5 != 0));
        }
        let eligible = tenants
            .into_iter()
            .filter(|&tenant| tenant % 3 != 0 && tenant % 5 != 0)
            .collect::<Vec<_>>();
        for &tenant in &account.tenants {
            initial.set(Field::RentPending, tenant, (1 << 32) + tenant as u64 + 1);
        }
        initial.set(Field::OccupiedPlots, firm, 1);
        initial.set(Field::MaintenanceDays, firm, 1);
        initial.set(Field::Housing, firm, 7);
        let payments = account
            .tenants
            .iter()
            .map(|&tenant| initial.get(Field::RentPending, tenant))
            .sum::<u64>();
        let workgroup = 64;
        let device = device(workgroup)?;
        let config =
            Configuration::new(&device, &scenario, &initial, &bad_econ_routing::Transports);
        let metadata = ActorMetadataRows::from_actors(&scenario, &initial.actors);
        let actors = device.tensor(&metadata.words());
        let run = |state: &CubeTensor, control: &ControlBuffer, step: fn(&EconomyHost<'_>)| {
            let economy = DeviceEconomy {
                device: &device,
                state,
                actors: &actors,
                config: &config,
            };
            step(&economy.hosted(control.tensor(), 0));
        };
        for capacity in [0, 65, 257, u32::MAX] {
            initial.set(Field::OutputTicks, firm, u64::from(capacity));
            let state = device.tensor(bytemuck::cast_slice(&encode(&initial.values)));
            let control = ControlBuffer::new(&device);
            let mut actual = initial.clone();
            run(&state, &control, assign_rentals);
            actual.values = decode(&device.read(&state)?);
            let departed = eligible[0];
            actual.set(Field::LivingMembers, departed, 0);
            device.write(&state, bytemuck::cast_slice(&encode(&actual.values)));
            run(&state, &control, collect_rents);
            actual.values = decode(&device.read(&state)?);
            control.check(&device)?;
            let housed = eligible
                .iter()
                .copied()
                .take(capacity as usize)
                .collect::<Vec<_>>();
            for &tenant in &account.tenants {
                assert_eq!(
                    actual.get(Field::HousingAvailable, tenant),
                    u64::from(housed.contains(&tenant) && tenant != departed)
                );
                assert_eq!(actual.get(Field::Landlord, tenant), firm as u64 + 1);
                assert_eq!(actual.get(Field::RentPending, tenant), 0);
            }
            assert_eq!(
                actual.get(Field::Housing, firm),
                u64::from(capacity) - housed.len() as u64
            );
            assert_eq!(
                actual.get(Field::Used, firm) - initial.get(Field::Used, firm),
                7 + housed.len() as u64
            );
            assert_eq!(
                actual.get(Field::Cash, firm),
                initial.get(Field::Cash, firm) + payments
            );
            assert_eq!(
                actual.get(Field::RentalIncome, firm),
                initial.get(Field::RentalIncome, firm) + payments
            );
            assert_eq!(actual.get(Field::Demand, firm), eligible.len() as u64 - 1);
            assert_eq!(actual.get(Field::Sales, firm), housed.len() as u64);
            assert_eq!(
                actual.get(Field::Unfilled, firm),
                (eligible.len() - 1).saturating_sub(housed.len()) as u64
            );
        }
        let mut overflow = initial.clone();
        overflow.set(Field::RentPending, account.tenants[0], u64::MAX);
        let state = device.tensor(bytemuck::cast_slice(&encode(&overflow.values)));
        let control = ControlBuffer::new(&device);
        run(&state, &control, collect_rents);
        assert!(
            control
                .read(&device)?
                .fault_flags()?
                .contains(FaultFlags::ARITHMETIC_OVERFLOW)
        );
        Ok(())
    }
}
