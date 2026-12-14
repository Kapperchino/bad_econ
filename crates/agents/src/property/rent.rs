use crate::*;
use bad_econ_domain::{FIRM_RENT_GRACE_DAYS, HousingState, food::FoodIncome};
pub use bad_econ_world::firms::obligation;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Tenants {
    Households,
    Firms,
}

#[cube]
pub fn household_quote(ledger: &Ledger<'_>, actor: u32) -> u32 {
    let mut quote = ledger.config.household_rent;
    let landlord = ledger.number(Field::Landlord, actor);
    if quote > 0 && landlord > 0 {
        quote = max(quote, ledger.number(Field::Price, landlord - 1));
    }
    quote
}

#[cube]
pub fn household_due(ledger: &Ledger<'_>, actor: u32) -> Ticks {
    let config = ledger.config;
    let units = select(
        config.rental_businesses > 0,
        ledger.number(Field::HousingAvailable, actor),
        crate::households::consumers(ledger, actor),
    );
    let charged = ledger.number(Field::LivingMembers, actor) > 0
        && ledger.number(Field::LandPlots, actor) == 0
        && (config.rental_businesses == 0 || ledger.number(Field::Landlord, actor) > 0);
    let daily = select(
        charged,
        times32(household_quote(ledger, actor), units),
        zero(),
    );
    plus(ledger.value(Field::RentArrears, actor), daily).value
}

#[cube]
pub fn collect(
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    actor: u32,
    #[comptime] tenants: Tenants,
) {
    let config = economy.ledger.config;
    if actor < config.actors {
        let household = economy.actors.kind(actor).is_household();
        let selected = match tenants {
            Tenants::Households => household,
            Tenants::Firms => !household,
        };
        if selected {
            let assigned =
                config.rental_businesses == 0 || economy.ledger.number(Field::Landlord, actor) > 0;
            let mut units = 0u32;
            let mut quote = 0u32;
            if comptime!(tenants == Tenants::Households) {
                units = select(
                    config.rental_businesses > 0,
                    economy.ledger.number(Field::HousingAvailable, actor),
                    crate::households::consumers(&economy.ledger, actor),
                );
                quote = household_quote(&economy.ledger, actor);
            }
            let mut daily = match tenants {
                Tenants::Households => select(
                    economy.ledger.number(Field::LivingMembers, actor) > 0
                        && economy.ledger.number(Field::LandPlots, actor) == 0,
                    times32(quote, units),
                    zero(),
                ),
                Tenants::Firms => select(
                    economy
                        .ledger
                        .code::<EnterpriseState>(actor)
                        .before(EnterpriseState::Liquidating),
                    select(
                        economy.actors.kind(actor).produces(Good::Housing),
                        zero(),
                        ticks(config.firm_rent, 0),
                    ),
                    zero(),
                ),
            };
            daily = select(assigned, daily, zero());
            let arrears = economy.ledger.value(Field::RentArrears, actor);
            let obligation = plus(arrears, daily).record(control);
            let cash = economy.ledger.value(Field::Cash, actor);
            let mut available = cash;
            if comptime!(tenants == Tenants::Households) {
                let ledger = &economy.ledger;
                let ration = food::HouseholdRation::new(ledger, actor);
                let reserve = times32(
                    ration.reserve(config),
                    food::HouseholdRation::shopping_days(config),
                );
                let uncommitted = positive(cash, ledger.value(Field::CartagePayable, actor));
                let mut funded = uncommitted;
                if comptime!(config.food.income == FoodIncome::PurchasingPower)
                    && quote > config.household_rent
                {
                    let next_order = times(
                        times32(ration.minimum(), config.coverage),
                        ledger.number(Field::FoodPrice, actor),
                    )
                    .record(control);
                    let base_rent = times32(config.household_rent, units);
                    funded = minimum(
                        uncommitted,
                        maximum(base_rent, positive(uncommitted, next_order)),
                    );
                }
                let food = ledger.stock_with_transit(good_word(Good::Bread), actor);
                available = select(lt(food.record(control), reserve), zero(), funded);
            }
            available = select(assigned, available, zero());
            let mut housing = 0u32;
            if comptime!(tenants == Tenants::Households) {
                let previous = economy.ledger.code::<HousingState>(actor);
                let supplied = config.rental_businesses == 0
                    || economy.ledger.number(Field::HousingAvailable, actor) > 0;
                let exempt = config.household_rent == 0
                    || economy.ledger.number(Field::LandPlots, actor) > 0
                    || economy.ledger.number(Field::LivingMembers, actor) == 0;
                let sheltered = exempt
                    || (assigned
                        && supplied
                        && (previous.is(HousingState::Housed) || !lt(available, obligation)));
                daily = select(sheltered, daily, zero());
                housing = Code::<HousingState>::select(
                    sheltered,
                    Code::<HousingState>::of(HousingState::Housed),
                    Code::<HousingState>::of(HousingState::Homeless),
                )
                .bits();
            }
            let due = plus(arrears, daily).record(control);
            let paid = minimum(available, due);
            let remaining = minus(due, paid);
            match tenants {
                Tenants::Households => {
                    let charged = !equal(daily, zero());
                    let partial = comptime!(config.household_members == HouseholdMembers::Multiple)
                        && charged
                        && config.rental_businesses > 0
                        && economy.ledger.number(Field::HousingAvailable, actor)
                            < crate::households::consumers(&economy.ledger, actor);
                    let evicted = partial || (charged && !equal(remaining, zero()));
                    economy.ledger.set_code(
                        actor,
                        Code::<HousingState>::select(
                            evicted,
                            Code::<HousingState>::of(HousingState::Homeless),
                            Code::<HousingState>::load(housing),
                        ),
                    );
                }
                Tenants::Firms => {
                    let previous = economy.ledger.number(Field::RentOverdueDays, actor);
                    let days = select(
                        equal(remaining, zero()),
                        0,
                        min(previous + 1, FIRM_RENT_GRACE_DAYS),
                    );
                    let status = economy.ledger.code::<EnterpriseState>(actor).bits();
                    let next = select(
                        days == FIRM_RENT_GRACE_DAYS,
                        max(
                            status,
                            code_word::<EnterpriseState>(EnterpriseState::Liquidating),
                        ),
                        status,
                    );
                    economy
                        .ledger
                        .set_number(Field::RentOverdueDays, actor, days);
                    economy
                        .ledger
                        .set_code(actor, Code::<EnterpriseState>::load(next));
                }
            }
            economy
                .ledger
                .increase(control, Field::RentPending, actor, paid);
            economy.ledger.set(Field::Cash, actor, minus(cash, paid));
            economy.ledger.set(Field::RentArrears, actor, remaining);
            economy
                .ledger
                .increase(control, Field::RentTreasury, actor, paid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configuration::Configuration;
    use anyhow::Result;
    use bad_econ_compute::{
        gpu::control::ControlBuffer,
        storage::layout::{decode, encode},
        system,
        system::{Config, dispatch},
        testing::device,
    };
    use bad_econ_domain::{Experiment, RentPolicy, Scenario, State};
    use bad_econ_world::tables::actor;

    #[derive(CubeType, CubeLaunch)]
    struct RentInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        control: Box<[u32]>,
    }

    #[system(threads)]
    #[access(
        reads(
            Actor::cartage_payable,
            Actor::food_need,
            Actor::food_price,
            Actor::goods_transit,
            Actor::housing_available,
            Actor::inventory,
            Actor::land_plots,
            Actor::landlord,
            Actor::living_members,
            Actor::nutrition_need,
            Actor::price
        ),
        writes(
            Actor::cash,
            Actor::enterprise_status,
            Actor::housing_status,
            Actor::rent_arrears,
            Actor::rent_overdue_days,
            Actor::rent_pending,
            Actor::rent_treasury
        )
    )]
    fn rent_collection(input: Config<RentInput>, members: Members) {
        let mut input = input.value;
        let control: &mut [u32] = &mut input.control;
        let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
        collect(&mut economy, control, members.item, Tenants::Firms);
        collect(&mut economy, control, members.item, Tenants::Households);
    }

    fn collect_rent(workgroup: u32, scenario: &Scenario, initial: &State) -> Result<State> {
        let device = device(workgroup)?;
        let config = Configuration::new(&device, scenario, initial, &bad_econ_routing::Transports);
        let state = device.tensor(bytemuck::cast_slice(&encode(&initial.values)));
        let metadata = ActorMetadataRows::from_actors(scenario, &initial.actors);
        let actors = device.tensor(&metadata.words());
        let control = ControlBuffer::new(&device);
        dispatch::<_, RentInput>(
            &device,
            rent_collection,
            Tiling::whole(ITEMS, initial.actors.len(), device.workgroup()),
            |_| RentInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                control: control.tensor().buffer_arg(),
            },
        );
        let mut actual = initial.clone();
        actual.values = decode(&device.read(&state)?);
        control.check(&device)?;
        Ok(actual)
    }

    struct TenantCase {
        actor: usize,
        living: u64,
        land: u64,
        status: EnterpriseState,
        cash: u64,
        arrears: u64,
        paid: u64,
        remaining: u64,
    }

    #[test]
    fn upkeep_rent_preserves_bread_and_freight_budgets_on_gpu() -> Result<()> {
        let mut config = Scenario::baseline(6, 42, Experiment::Concentrated)?
            .config()
            .clone();
        config.food = Some(bad_econ_domain::food::FoodPolicy::industrial());
        config.rent = Some(RentPolicy {
            household_daily: 2,
            firm_daily: 0,
        });
        let coverage = u64::from(config.coverage);
        let scenario = Scenario::new(config)?;
        let mut initial = scenario.initial()?;
        let tenant = 0;
        let landlord = initial.get(Field::Landlord, tenant) as usize - 1;
        initial.set(Field::Price, landlord, 10);
        initial.set(Field::LandPlots, tenant, 0);
        initial.set(Field::LivingMembers, tenant, 1);
        initial.set(Field::HousingAvailable, tenant, 1);
        initial.set(Field::NutritionNeed, tenant, 2);
        initial.set(Field::FoodPrice, tenant, 5);
        initial.set(
            Field::Bread,
            tenant,
            2 * (coverage + scenario.ring() as u64),
        );
        let bread_cash = 2 * 5 * coverage;
        let freight = 10;
        initial.set(Field::Cash, tenant, bread_cash + freight + 8);
        initial.set(Field::CartagePayable, tenant, freight);
        let actual = collect_rent(64, &scenario, &initial)?;
        assert_eq!(actual.get(Field::Cash, tenant), bread_cash + freight);
        assert_eq!(actual.get(Field::RentPending, tenant), 8);
        assert_eq!(actual.get(Field::RentArrears, tenant), 2);
        Ok(())
    }

    #[test]
    fn rent_exemptions_partial_payments_and_arrears_settle_on_gpu() -> Result<()> {
        const TENANT: TenantCase = TenantCase {
            actor: 0,
            living: 1,
            land: 0,
            status: EnterpriseState::Operating,
            cash: 100,
            arrears: 0,
            paid: 0,
            remaining: 0,
        };
        const FIRM: TenantCase = TenantCase {
            living: 0,
            ..TENANT
        };
        let cases = [
            TenantCase {
                actor: 0,
                land: 1,
                ..TENANT
            },
            TenantCase {
                actor: 1,
                remaining: 60,
                ..TENANT
            },
            TenantCase {
                actor: 2,
                cash: 25,
                paid: 25,
                remaining: 35,
                ..TENANT
            },
            TenantCase {
                actor: 3,
                living: 0,
                ..TENANT
            },
            TenantCase {
                actor: 4,
                arrears: 75,
                paid: 100,
                remaining: 35,
                ..TENANT
            },
            TenantCase {
                actor: 5,
                land: 1,
                arrears: 40,
                paid: 40,
                ..TENANT
            },
            TenantCase {
                actor: 6,
                paid: 60,
                ..FIRM
            },
            TenantCase {
                actor: 7,
                status: EnterpriseState::Dormant,
                cash: 25,
                paid: 25,
                remaining: 35,
                ..FIRM
            },
            TenantCase {
                actor: 8,
                status: EnterpriseState::Closed,
                ..FIRM
            },
            TenantCase {
                actor: 9,
                status: EnterpriseState::Forming,
                paid: 60,
                ..FIRM
            },
        ];
        let mut config = Scenario::baseline(6, 42, Experiment::Concentrated)?
            .config()
            .clone();
        config.firms = 4;
        config.food = Some(bad_econ_domain::food::FoodPolicy::industrial());
        config.rent = Some(RentPolicy {
            household_daily: 60,
            firm_daily: 60,
        });
        let scenario = Scenario::new(config)?;
        let mut initial = scenario.initial()?;
        for case in &cases {
            initial.set(Field::HousingAvailable, case.actor, 1);
            initial.set(Field::LivingMembers, case.actor, case.living);
            initial.set(Field::NutritionNeed, case.actor, case.living);
            initial.set(Field::FoodNeed, case.actor, case.living * 10);
            initial.set(Field::LandPlots, case.actor, case.land);
            initial.set(Field::EnterpriseStatus, case.actor, case.status as u64);
            initial.set(Field::Cash, case.actor, case.cash);
            initial.set(Field::RentArrears, case.actor, case.arrears);
            initial.set(Field::RentTreasury, case.actor, 1 << 32);
            let food = initial.get(Field::NutritionNeed, case.actor)
                * (2 * u64::from(scenario.config().coverage));
            let stock = match case.actor {
                1 => food - 1,
                4 => 0,
                _ => food,
            };
            initial.set(Field::Bread, case.actor, stock);
            if case.actor == 4 {
                initial.values[(TRANSIT_FIELDS + Good::Bread as usize - 1)
                    * initial.actors.len()
                    + case.actor] = food;
            }
        }
        for workgroup in [32, 128] {
            let actual = collect_rent(workgroup, &scenario, &initial)?;
            for case in &cases {
                assert_eq!(actual.get(Field::Cash, case.actor), case.cash - case.paid);
                assert_eq!(
                    actual.get(Field::RentTreasury, case.actor),
                    (1 << 32) + case.paid
                );
                assert_eq!(actual.get(Field::RentArrears, case.actor), case.remaining);
            }
            for (actor, housing) in [
                HousingState::Housed,
                HousingState::Homeless,
                HousingState::Homeless,
                HousingState::Housed,
                HousingState::Homeless,
                HousingState::Housed,
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(actual.get(Field::HousingStatus, actor), housing as u64);
            }
            assert_eq!(actual.get(Field::RentOverdueDays, 7), 1);
        }
        Ok(())
    }

    #[test]
    fn housing_recovery_and_thirty_day_firm_eviction_run_on_gpu() -> Result<()> {
        struct RentCase {
            housing: HousingState,
            status: EnterpriseState,
            overdue: u64,
            cash: u64,
            arrears: u64,
            paid: u64,
            remaining: u64,
            next_housing: HousingState,
            next_status: EnterpriseState,
            next_overdue: u64,
        }
        const SETTLED: RentCase = RentCase {
            housing: HousingState::Housed,
            status: EnterpriseState::Operating,
            overdue: 0,
            cash: 0,
            arrears: 0,
            paid: 0,
            remaining: 0,
            next_housing: HousingState::Housed,
            next_status: EnterpriseState::Operating,
            next_overdue: 0,
        };
        let households = [
            RentCase {
                cash: 59,
                paid: 59,
                remaining: 1,
                next_housing: HousingState::Homeless,
                ..SETTLED
            },
            RentCase {
                cash: 60,
                paid: 60,
                ..SETTLED
            },
            RentCase {
                housing: HousingState::Homeless,
                arrears: 60,
                remaining: 60,
                next_housing: HousingState::Homeless,
                ..SETTLED
            },
            RentCase {
                housing: HousingState::Homeless,
                cash: 60,
                arrears: 60,
                paid: 60,
                next_housing: HousingState::Homeless,
                ..SETTLED
            },
            RentCase {
                housing: HousingState::Homeless,
                cash: 120,
                arrears: 60,
                paid: 120,
                ..SETTLED
            },
            RentCase {
                housing: HousingState::Homeless,
                cash: 119,
                arrears: 60,
                paid: 60,
                next_housing: HousingState::Homeless,
                ..SETTLED
            },
        ];
        let firms = [
            RentCase {
                overdue: 28,
                arrears: 1680,
                remaining: 1740,
                next_overdue: 29,
                ..SETTLED
            },
            RentCase {
                overdue: 29,
                arrears: 1740,
                remaining: 1800,
                next_status: EnterpriseState::Liquidating,
                next_overdue: 30,
                ..SETTLED
            },
            RentCase {
                status: EnterpriseState::Dormant,
                overdue: 29,
                cash: 1800,
                arrears: 1740,
                paid: 1800,
                next_status: EnterpriseState::Dormant,
                ..SETTLED
            },
            RentCase {
                status: EnterpriseState::Forming,
                overdue: 29,
                arrears: 1740,
                remaining: 1800,
                next_status: EnterpriseState::Liquidating,
                next_overdue: 30,
                ..SETTLED
            },
            RentCase {
                status: EnterpriseState::Closed,
                overdue: 30,
                arrears: 1800,
                remaining: 1800,
                next_status: EnterpriseState::Closed,
                next_overdue: 30,
                ..SETTLED
            },
            RentCase {
                status: EnterpriseState::Liquidating,
                overdue: 30,
                cash: 100,
                arrears: 1800,
                paid: 100,
                remaining: 1700,
                next_status: EnterpriseState::Liquidating,
                next_overdue: 30,
                ..SETTLED
            },
        ];
        let cases = households.into_iter().chain(firms).collect::<Vec<_>>();
        let mut policy = Scenario::baseline(6, 42, Experiment::Concentrated)?
            .config()
            .clone();
        policy.firms = 6;
        policy.rent = Some(RentPolicy {
            household_daily: 60,
            firm_daily: 60,
        });
        let scenario = Scenario::new(policy)?;
        let mut initial = scenario.initial()?;
        for (actor, case) in cases.iter().enumerate() {
            let living = u64::from(initial.actors.kind(actor).is_household());
            initial.set(Field::HousingAvailable, actor, 1);
            initial.set(Field::LivingMembers, actor, living);
            initial.set(Field::FoodNeed, actor, living);
            initial.set(Field::LandPlots, actor, 0);
            initial.set(Field::HousingStatus, actor, case.housing as u64);
            initial.set(Field::EnterpriseStatus, actor, case.status as u64);
            initial.set(Field::RentOverdueDays, actor, case.overdue);
            initial.set(Field::Cash, actor, case.cash);
            initial.set(Field::RentArrears, actor, case.arrears);
            initial.set(Field::Bread, actor, 1000);
        }
        for workgroup in [32, 128] {
            let actual = collect_rent(workgroup, &scenario, &initial)?;
            for (actor, case) in cases.iter().enumerate() {
                assert_eq!(
                    actual.get(Field::Cash, actor),
                    case.cash - case.paid,
                    "actor {actor}"
                );
                assert_eq!(
                    actual.get(Field::RentTreasury, actor),
                    case.paid,
                    "actor {actor}"
                );
                assert_eq!(
                    actual.get(Field::RentArrears, actor),
                    case.remaining,
                    "actor {actor}"
                );
                assert_eq!(
                    actual.get(Field::HousingStatus, actor),
                    case.next_housing as u64,
                    "actor {actor}"
                );
                assert_eq!(
                    actual.get(Field::EnterpriseStatus, actor),
                    case.next_status as u64,
                    "actor {actor}"
                );
                assert_eq!(
                    actual.get(Field::RentOverdueDays, actor),
                    case.next_overdue,
                    "actor {actor}"
                );
            }
        }
        Ok(())
    }
}
