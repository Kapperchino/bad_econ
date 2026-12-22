use crate::*;
use bad_econ_domain::{FIRM_RENT_GRACE_DAYS, HousingState, food::FoodIncome};
use bad_econ_world::{
    business::premises_rent,
    service::unfunded_freight,
    tables::{Actor, ActorRow, ActorView, Actors},
};

use crate::households;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Tenants {
    Households,
    Firms,
}

#[cube]
pub fn landlord_of(actors: &Actors, household: &ActorView) -> ActorView {
    actors.at(Ref::<Actor>::new(assigned_row(
        household.landlord().extract(LOW_WORD),
    )))
}

#[cube]
fn household_quote(config: &EconomyConfig, household: &ActorView, landlord: &ActorView) -> u32 {
    let quote = config.household_rent;
    select(
        quote > 0 && household.landlord().extract(LOW_WORD) > 0,
        landlord.price().extract(LOW_WORD),
        quote,
    )
}

#[cube]
pub fn current_quote(config: &EconomyConfig, actors: &Actors, household: &ActorView) -> u32 {
    household_quote(config, household, &landlord_of(actors, household))
}

#[cube]
pub fn household_due(config: &EconomyConfig, household: &ActorView, landlord: &ActorView) -> Ticks {
    let units = select(
        config.rental_businesses > 0,
        household.housing_available().extract(LOW_WORD),
        households::consumers(config, household),
    );
    let charged = household.living_members().extract(LOW_WORD) > 0
        && household.land_plots().extract(LOW_WORD) == 0
        && (config.rental_businesses == 0 || household.landlord().extract(LOW_WORD) > 0);
    let daily = select(
        charged,
        times32(household_quote(config, household, landlord), units),
        zero(),
    );
    plus(household.rent_arrears(), daily).value
}

#[cube]
pub fn settle_rent(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    tenant: &mut ActorRow,
    landlord: &ActorView,
    #[comptime] tenants: Tenants,
    control: &mut [u32],
) {
    if tenant.id().row() < config.actors {
        let household = profiles.at(Ref::beside(tenant.id())).kind().is_household();
        let selected = match tenants {
            Tenants::Households => household,
            Tenants::Firms => !household,
        };
        if selected {
            let assigned = config.rental_businesses == 0 || tenant.landlord().extract(LOW_WORD) > 0;
            let mut units = 0u32;
            let mut quote = 0u32;
            if comptime!(tenants == Tenants::Households) {
                units = select(
                    config.rental_businesses > 0,
                    tenant.housing_available().extract(LOW_WORD),
                    households::consumers(config, &tenant.view()),
                );
                quote = household_quote(config, &tenant.view(), landlord);
            }
            let mut daily = match tenants {
                Tenants::Households => select(
                    tenant.living_members().extract(LOW_WORD) > 0
                        && tenant.land_plots().extract(LOW_WORD) == 0,
                    times32(quote, units),
                    zero(),
                ),
                Tenants::Firms => select(
                    tenant
                        .code::<EnterpriseState>()
                        .before(EnterpriseState::Liquidating),
                    select(
                        profiles
                            .at(Ref::beside(tenant.id()))
                            .kind()
                            .produces(Good::Housing),
                        zero(),
                        premises_rent(config, profiles, &tenant.view()),
                    ),
                    zero(),
                ),
            };
            daily = select(assigned, daily, zero());
            if comptime!(tenants == Tenants::Firms) {
                tenant.set_premises_rent(daily);
            }
            let arrears = tenant.rent_arrears();
            let obligation = plus(arrears, daily).record(control);
            let cash = tenant.cash();
            let mut available = cash;
            if comptime!(tenants == Tenants::Households) {
                let uncommitted = positive(cash, unfunded_freight(config, &tenant.view()));
                let mut funded = uncommitted;
                if comptime!(config.food.income == FoodIncome::PurchasingPower)
                    && quote > config.household_rent
                {
                    let ration = food::HouseholdRation::of(&tenant.view());
                    let next_order = times(
                        times32(ration.minimum(), config.coverage),
                        tenant.food_price().extract(LOW_WORD),
                    )
                    .record(control);
                    let base_rent = times32(config.household_rent, units);
                    funded = minimum(
                        uncommitted,
                        maximum(base_rent, positive(uncommitted, next_order)),
                    );
                }
                available = funded;
            }
            available = select(assigned, available, zero());
            let mut housing = 0u32;
            if comptime!(tenants == Tenants::Households) {
                let previous = tenant.code::<HousingState>();
                let supplied = config.rental_businesses == 0
                    || tenant.housing_available().extract(LOW_WORD) > 0;
                let exempt = config.household_rent == 0
                    || tenant.land_plots().extract(LOW_WORD) > 0
                    || tenant.living_members().extract(LOW_WORD) == 0;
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
                        && tenant.housing_available().extract(LOW_WORD)
                            < households::consumers(config, &tenant.view());
                    let evicted = partial || (charged && !equal(remaining, zero()));
                    tenant.set_code(Code::<HousingState>::select(
                        evicted,
                        Code::<HousingState>::of(HousingState::Homeless),
                        Code::<HousingState>::load(housing),
                    ));
                }
                Tenants::Firms => {
                    let previous = tenant.rent_overdue_days().extract(LOW_WORD);
                    let days = select(
                        equal(remaining, zero()),
                        0,
                        min(previous + 1, FIRM_RENT_GRACE_DAYS),
                    );
                    let status = tenant.code::<EnterpriseState>().bits();
                    let next = select(
                        days == FIRM_RENT_GRACE_DAYS,
                        max(
                            status,
                            code_word::<EnterpriseState>(EnterpriseState::Liquidating),
                        ),
                        status,
                    );
                    tenant.set_rent_overdue_days(ticks(days, 0));
                    tenant.set_code(Code::<EnterpriseState>::load(next));
                }
            }
            tenant.add_rent_pending(paid);
            tenant.set_cash(minus(cash, paid));
            tenant.set_rent_arrears(remaining);
            tenant.add_rent_treasury(paid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configuration::Configured;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, world::Version};
    use bad_econ_domain::{Experiment, RentPolicy, Scenario, State};
    use bad_econ_world::{
        host::Control,
        world::{Opening, World},
    };

    #[system(over = Actor)]
    fn rent_collection(
        mut row: ActorRow,
        config: EconomyConfig,
        profiles: Profiles<Reading>,
        actors: Actors,
        mut control: Control,
    ) {
        let landlord = landlord_of(&actors, &row.view());
        settle_rent(
            &config,
            &profiles,
            &mut row,
            &landlord,
            Tenants::Firms,
            &mut control.words,
        );
        settle_rent(
            &config,
            &profiles,
            &mut row,
            &landlord,
            Tenants::Households,
            &mut control.words,
        );
    }

    fn collect_rent(workgroup: u32, scenario: &Scenario, initial: &State) -> Result<State> {
        let device = device(workgroup)?;
        let config = Configured::new(&device, scenario, initial, &bad_econ_routing::Transports);
        let opening = Opening {
            scenario: scenario.clone(),
            state: initial.clone(),
            config,
            capacity: initial.actors.len(),
            balances: Vec::new(),
        };
        let world = World::new(&device, opening)?;
        world.play().run(rent_collection);
        world.check()?;
        let mut actual = initial.clone();
        actual.values = world.ledger(Version::Live)?;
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
                paid: 60,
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
                HousingState::Housed,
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
