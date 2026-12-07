use crate::domain::{
    landlords::{EXPANSION_OCCUPANCY_PERCENT, MAINTENANCE_DAYS},
    property::CONSTRUCTION_WORK_PER_PLOT,
};
use crate::simulation::economy::buffers::DeviceEconomy;
use crate::simulation::economy::*;
use crate::simulation::storage::rows::{RecordView, word_layout};
use crate::simulation::system::{Kernel, Partitioning};
use burn_wgpu::CubeTensor;

word_layout!(RentalAccountRecord {
    firm: u32 => FIRM,
    start: u32 => START,
    end: u32 => END,
});

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum RentalStage {
    Reset,
    Supply,
    Allocate,
    Accounts,
}

#[derive(CubeType, CubeLaunch)]
struct RentalInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    control: Box<[u32]>,
    #[cube(comptime)]
    stage: RentalStage,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[derive(CubeType)]
struct RentalTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    control: Box<[u32]>,
    #[cube(comptime)]
    stage: RentalStage,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl RentalTiles {
    fn of(input: RentalInput) -> RentalTiles {
        RentalTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            control: input.control,
            stage: comptime!(input.stage),
            scan: comptime!(input.scan),
        }
    }
}

struct RentalBusinesses;

#[cube]
impl Kernel for RentalBusinesses {
    type Input = RentalInput;

    fn execute(input: RentalInput, space: &Partitioning) {
        let mut input = RentalTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                let group = match comptime!(input.stage) {
                    RentalStage::Allocate | RentalStage::Accounts => members.group,
                    _ => members.item,
                };
                let count = match comptime!(input.stage) {
                    RentalStage::Reset => input.config.actors,
                    _ => input.config.rental_businesses,
                };
                if group < count {
                    match comptime!(input.stage) {
                        RentalStage::Reset => {
                            economy.ledger.set_number(Field::HousingAvailable, group, 0);
                            economy.ledger.set_number(Field::Landlord, group, 0);
                        }
                        RentalStage::Supply => {
                            RentalGroup::new(&input.config, group)
                                .open(&mut input.control, &mut economy.ledger);
                        }
                        RentalStage::Allocate => {
                            RentalGroup::new(&input.config, group).allocate(
                                &mut input.control,
                                &mut economy,
                                input.scan,
                                &members,
                            );
                        }
                        RentalStage::Accounts => {
                            RentalGroup::new(&input.config, group).settle(
                                &mut input.control,
                                &mut economy,
                                &members,
                            );
                        }
                    }
                }
            }
        }
    }
}

pub(in crate::simulation) fn launch(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
    control: &CubeTensor,
    phase: Phase,
) {
    let stages: &[RentalStage] = match (config.rental_businesses, phase) {
        (0, _) => &[],
        (_, Phase::Observation) => &[
            RentalStage::Reset,
            RentalStage::Supply,
            RentalStage::Allocate,
        ],
        (_, Phase::AccountsDecisions) => &[RentalStage::Accounts],
        _ => &[],
    };
    for &stage in stages {
        let count = match stage {
            RentalStage::Reset => config.actors as usize,
            RentalStage::Allocate | RentalStage::Accounts => {
                config.rental_businesses as usize * device.workgroup as usize
            }
            _ => config.rental_businesses as usize,
        };
        RentalBusinesses::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup),
            |_| RentalInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                control: control.buffer_arg(),
                stage,
                scan: parallel::ScanMode::new(device),
            },
        );
    }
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
fn construction_price(ledger: &Ledger<'_>, firm: u32) -> u32 {
    max(ledger.number(Field::FirstInputCost, firm), 1)
}

#[cube]
fn upkeep_cost(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks {
    times(maintenance(ledger, firm), construction_price(ledger, firm)).record(control)
}

#[cube]
pub(in crate::simulation::economy) fn maintenance_due(ledger: &Ledger<'_>, firm: u32) -> Ticks {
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
    let work = minimum(due, ledger.value(Field::Construction, firm));
    if !equal(work, zero()) {
        property::PropertySite::new(firm).consume(
            ledger,
            control,
            good_word(Good::Construction),
            work,
        );
        ledger.increase(control, Field::MaintenanceWork, firm, work);
    }
    if maintenance_expired(&*ledger, firm) && equal(work, due) {
        ledger.set_number(Field::MaintenanceDays, firm, MAINTENANCE_DAYS);
        ledger.set(Field::MaintenanceWork, firm, zero());
    }
}

#[cube]
fn rental_units(economy: &EconomyView<'_>, tenant: u32) -> u32 {
    let renter = economy.actors.kind(tenant).is_household()
        && economy.ledger.number(Field::LandPlots, tenant) == 0
        && economy.ledger.number(Field::LivingMembers, tenant) > 0;
    select(renter, consumption::consumers(&economy.ledger, tenant), 0)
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
        property::PropertySite::new(firm).consume(
            ledger,
            control,
            good_word(Good::Housing),
            expired,
        );
        let days = ledger.number(Field::MaintenanceDays, firm);
        let operating = ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating);
        let capacity = times32(
            ledger.number(Field::OccupiedPlots, firm),
            ledger.number(Field::OutputTicks, firm),
        );
        let open = operating && (days > 0 || ledger.config.household_rent > 0);
        let supply = select(open, capacity, zero());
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
            self.post_rent(control, &mut economy.ledger, occupied.extract(LOW_WORD));
            property::PropertySite::new(firm).consume(
                &mut economy.ledger,
                control,
                good_word(Good::Housing),
                occupied,
            );
        }
    }

    fn post_rent(&self, control: &mut [u32], ledger: &mut Ledger<'_>, units: u32) {
        let firm = self.firm;
        let config = ledger.config;
        let mut quote = config.household_rent;
        if units > 0 && quote > 0 {
            let cycle = upkeep_cost(&*ledger, control, firm);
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

    fn settle(&self, control: &mut [u32], economy: &mut EconomyView<'_>, members: &Members) {
        let collected = self.receipts(control, economy, members);
        if members.unit == 0 {
            self.close(control, economy, collected);
        }
    }

    fn close(&self, control: &mut [u32], economy: &mut EconomyView<'_>, collected: RentalReceipts) {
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
        let upkeep = upkeep_cost(&economy.ledger, control, firm);
        self.develop(economy, collected.households, upkeep);
        let project = economy.ledger.value(Field::ConstructionRemaining, firm);
        let interested = enterprises::expands(&*economy, firm);
        let planned = select(
            interested && self.expansion_demand(&economy.ledger, collected.households),
            maximum(project, ticks(CONSTRUCTION_WORK_PER_PLOT, 0)),
            project,
        );
        let reserve = plus(
            upkeep,
            times(planned, construction_price(&economy.ledger, firm)).record(control),
        )
        .record(control);
        economy.ledger.set(Field::OperatingReserve, firm, reserve);
    }

    fn expansion_demand(&self, ledger: &Ledger<'_>, demand: u32) -> bool {
        let firm = self.firm;
        let capacity = times32(
            ledger.number(Field::OccupiedPlots, firm),
            ledger.number(Field::OutputTicks, firm),
        );
        !lt(
            divide(times32(demand, 100), EXPANSION_OCCUPANCY_PERCENT),
            maximum(capacity, ticks(1, 0)),
        )
    }

    fn develop(&self, economy: &mut EconomyView<'_>, demand: u32, upkeep: Ticks) {
        let firm = self.firm;
        let config = economy.ledger.config;
        let site = property::PropertySite::new(firm);
        let ready = !site.has_construction_project(&economy.ledger);
        let cost = times32(
            CONSTRUCTION_WORK_PER_PLOT,
            construction_price(&economy.ledger, firm),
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
            if comptime!(config.property_mode == Feature::Disabled) {
                economy.ledger.set_number(Field::ReservedPlots, firm, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{
        Experiment, Scenario, enterprise::ExpansionPolicy, landlords::RentalRegistry,
    };
    use crate::simulation::economy::configuration::Configuration;
    use crate::{
        simulation::{
            gpu::control::ControlBuffer,
            storage::layout::{decode, encode},
        },
        tests::support::device,
    };
    use anyhow::Result;

    #[test]
    fn rental_batches_preserve_tenant_priority_wide_payments_and_overflow_on_gpu() -> Result<()> {
        let mut policy = Scenario::industrial(1031, 42, Experiment::Concentrated)?
            .config()
            .clone();
        policy.expansion = ExpansionPolicy {
            small_business_per_mille: crate::domain::PerMille::ZERO,
            industrial_per_mille: crate::domain::PerMille::ZERO,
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
        let config = Configuration::new(&device, &scenario, &initial);
        let metadata = ActorMetadataRows::from_actors(&scenario, &initial.actors);
        let actors = device.tensor(&metadata.words());
        for capacity in [0, 65, 257, u32::MAX] {
            initial.set(Field::OutputTicks, firm, u64::from(capacity));
            let state = device.tensor(bytemuck::cast_slice(&encode(&initial.values)));
            let control = ControlBuffer::new(&device);
            let mut actual = initial.clone();
            launch(
                DeviceEconomy {
                    device: &device,
                    state: &state,
                    actors: &actors,
                    config: &config,
                },
                control.tensor(),
                Phase::Observation,
            );
            actual.values = decode(&device.read(&state)?);
            let departed = eligible[0];
            actual.set(Field::LivingMembers, departed, 0);
            device.write(&state, bytemuck::cast_slice(&encode(&actual.values)));
            launch(
                DeviceEconomy {
                    device: &device,
                    state: &state,
                    actors: &actors,
                    config: &config,
                },
                control.tensor(),
                Phase::AccountsDecisions,
            );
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
        launch(
            DeviceEconomy {
                device: &device,
                state: &state,
                actors: &actors,
                config: &config,
            },
            control.tensor(),
            Phase::AccountsDecisions,
        );
        assert!(
            control
                .read(&device)?
                .fault_flags()?
                .contains(FaultFlags::ARITHMETIC_OVERFLOW)
        );
        Ok(())
    }
}
