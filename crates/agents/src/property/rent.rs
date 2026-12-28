use crate::households;
use crate::*;
use bad_econ_core::table::Unique;
use bad_econ_domain::{FIRM_RENT_GRACE_DAYS, HousingState, Parting, food::FoodIncome};
use bad_econ_world::{
    business::premises_rent,
    crews::Roster,
    lodgings::{average_rent, owe_landlords, trim_homes},
    purses::{Fortune, Wallets},
    service::unfunded_freight,
    tables::{Actor, ActorRow, ActorView, Actors, Crew},
};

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
fn assigned(config: &EconomyConfig, tenant: &ActorView) -> bool {
    config.rental_businesses == 0 || tenant.landlord().extract(LOW_WORD) > 0
}

#[cube]
fn rented_units(config: &EconomyConfig, household: &ActorView) -> u32 {
    select(
        config.rental_businesses > 0,
        household.housing_available().extract(LOW_WORD),
        households::consumers(config, household),
    )
}

#[cube]
fn daily_rent(config: &EconomyConfig, household: &ActorView, quote: u32) -> Ticks {
    let charged = household.living_members().extract(LOW_WORD) > 0
        && household.land_plots().extract(LOW_WORD) == 0
        && assigned(config, household);
    select(
        charged,
        times32(quote, rented_units(config, household)),
        zero(),
    )
}

#[cube]
pub fn household_due(config: &EconomyConfig, household: &ActorView, landlord: &ActorView) -> Ticks {
    let quote = household_quote(config, household, landlord);
    plus(
        household.rent_arrears(),
        daily_rent(config, household, quote),
    )
    .value
}

#[cube]
fn rent_budget(
    config: &EconomyConfig,
    household: &ActorView,
    quote: u32,
    control: &mut [u32],
) -> Ticks {
    let uncommitted = positive(household.cash(), unfunded_freight(config, household));
    let mut budget = uncommitted;
    if comptime!(config.food.income == FoodIncome::PurchasingPower) && quote > config.household_rent
    {
        let ration = food::HouseholdRation::of(household);
        let next_order = times(
            times32(ration.minimum(), config.coverage),
            household.food_price().extract(LOW_WORD),
        )
        .record(control);
        let base_rent = times32(config.household_rent, rented_units(config, household));
        budget = minimum(
            uncommitted,
            maximum(base_rent, positive(uncommitted, next_order)),
        );
    }
    budget
}

#[cube]
fn pay_rent(tenant: &mut ActorRow, daily: Ticks, budget: Ticks, control: &mut [u32]) -> Ticks {
    let cash = tenant.cash();
    let due = plus(tenant.rent_arrears(), daily).record(control);
    let paid = minimum(budget, due);
    let remaining = minus(due, paid);
    tenant.set_cash(minus(cash, paid));
    tenant.set_rent_arrears(remaining);
    tenant.add_rent_pending(paid);
    tenant.add_rent_treasury(paid);
    remaining
}

#[cube]
pub fn settle_firm_rent(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    control: &mut [u32],
) {
    let kind = profiles.at(Ref::beside(firm.id())).kind();
    if !kind.is_household() {
        let assigned = assigned(config, &firm.view());
        let status = firm.code::<EnterpriseState>();
        let charged = assigned
            && !kind.produces(Good::Housing)
            && status.before(EnterpriseState::Liquidating);
        let daily = select(
            charged,
            premises_rent(config, profiles, &firm.view()),
            zero(),
        );
        let budget = select(assigned, firm.cash(), zero());
        firm.set_premises_rent(daily);
        let remaining = pay_rent(firm, daily, budget, control);
        let overdue = firm.rent_overdue_days().extract(LOW_WORD);
        let days = select(
            equal(remaining, zero()),
            0,
            min(overdue + 1, FIRM_RENT_GRACE_DAYS),
        );
        let evicted = days == FIRM_RENT_GRACE_DAYS && status.before(EnterpriseState::Liquidating);
        firm.set_rent_overdue_days(ticks(days, 0));
        firm.set_code(Code::<EnterpriseState>::select(
            evicted,
            Code::<EnterpriseState>::of(EnterpriseState::Liquidating),
            status,
        ));
    }
}

#[derive(CubeType)]
struct Lodging {
    people: u32,
    quote: u64,
    arrears: u64,
    each: u64,
    lodged: u32,
    billed: u32,
    exempt: bool,
}

#[cube]
impl Lodging {
    fn afforded(
        config: &EconomyConfig,
        tenant: &ActorView,
        fortune: &Fortune,
        quote: u32,
        budget: Ticks,
    ) -> Lodging {
        let people = households::consumers(config, tenant);
        let housed = min(rented_units(config, tenant), people);
        let settled = tenant.code::<HousingState>().is(HousingState::Housed);
        let owed = quotient_up(
            native(tenant.rent_arrears()),
            u64::cast_from(max(people, 1)),
        );
        let each = u64::cast_from(quote) + select(settled && housed < people, 0u64, owed);
        let affordable = select(
            each == 0,
            u64::cast_from(housed),
            fortune.able_to_pay(each, budget),
        );
        let lodged = select(
            assigned(config, tenant),
            u32::cast_from(min(affordable, u64::cast_from(housed))),
            0,
        );
        let exempt = config.household_rent == 0
            || tenant.land_plots().extract(LOW_WORD) > 0
            || tenant.living_members().extract(LOW_WORD) == 0;
        let staying = select(settled && assigned(config, tenant), housed, lodged);
        Lodging {
            people,
            quote: u64::cast_from(quote),
            arrears: native(tenant.rent_arrears()),
            each,
            lodged,
            billed: select(exempt, 0, staying),
            exempt,
        }
    }

    fn turned_out(&self, workers: u32) -> u32 {
        let leaving = u64::cast_from(self.people - self.lodged) * u64::cast_from(workers);
        select(
            self.exempt || self.lodged == 0,
            0,
            u32::cast_from(quotient(leaving, u64::cast_from(max(self.people, 1)))),
        )
    }
}

#[cube]
fn shared_quote(roster: &Roster, actors: &Actors, tenant: &ActorView, quote: u32) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => quote,
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(tenant.id().row()));
            average_rent(&crew, actors, quote)
        }
    }
}

#[cube]
fn own_share(roster: &Roster, lodging: &Lodging, fortune: &Fortune, budget: Ticks) -> Ticks {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => budget,
        ComptimeOption::Some(_) => {
            let unable = lodging.billed - min(lodging.lodged, lodging.billed);
            let paying = u64::cast_from(max(lodging.billed - unable, 1));
            let scraped = fortune.held_below(lodging.each, unable);
            let current = lodging.each * paying + scraped;
            let homeless = u64::cast_from(lodging.people - min(lodging.billed, lodging.people));
            let theirs = min(homeless * lodging.quote, lodging.arrears);
            let old_debt = select(
                lodging.each == lodging.quote,
                lodging.arrears - theirs,
                0u64,
            );
            minimum(budget, narrowed(current + old_debt))
        }
    }
}

#[cube]
pub fn settle_household_rent(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    household: &mut ActorRow,
    landlord: &ActorView,
    actors: &Actors,
    wallets: &Wallets,
    roster: &Roster,
    control: &mut [u32],
) {
    if profiles
        .at(Ref::beside(household.id()))
        .kind()
        .is_household()
    {
        let tenant = household.view();
        let quote = shared_quote(
            roster,
            actors,
            &tenant,
            household_quote(config, &tenant, landlord),
        );
        let budget = select(
            assigned(config, &tenant),
            rent_budget(config, &tenant, quote, control),
            zero(),
        );
        let mut fortune = wallets.open(&tenant);
        let lodging = Lodging::afforded(config, &tenant, &fortune, quote, budget);
        let before = household.cash();
        let daily = times32(quote, lodging.billed);
        let budget = own_share(roster, &lodging, &fortune, budget);
        pay_rent(household, daily, budget, control);
        let paid = minus(before, household.cash());
        fortune.pay(paid);
        wallets.close(&fortune);
        if comptime!(config.household_members == HouseholdMembers::Multiple) {
            #[comptime]
            match &roster.crews {
                ComptimeOption::None => {
                    let team = households::team(config, &household.view());
                    let leaving = lodging.turned_out(team);
                    if leaving > 0 && equal(household.parting_workers(), zero()) {
                        household.set_parting_workers(ticks(leaving, 0));
                        household.set_code(Code::<Parting>::of(Parting::Unhoused));
                    }
                }
                ComptimeOption::Some(crews) => {
                    let own = Ref::<Crew>::new(household.id().row());
                    let mut crew = crews.claim(Unique::<Crew>::assume(own));
                    owe_landlords(&mut crew, actors, paid);
                    if config.rental_businesses > 0 && !lodging.exempt {
                        trim_homes(&mut crew, lodging.lodged);
                    }
                }
            }
        }
        if config.rental_businesses > 0 && !lodging.exempt {
            household.set_housing_available(ticks(lodging.lodged, 0));
        }
        household.set_code(Code::<HousingState>::select(
            lodging.exempt || lodging.lodged > 0,
            Code::<HousingState>::of(HousingState::Housed),
            Code::<HousingState>::of(HousingState::Homeless),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configuration::Configured;
    use anyhow::{Context, Result};
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, world::Version};
    use bad_econ_domain::{
        Detail, Economy, Experiment, GroupTarget, PURSE_WORDS, RentPolicy, Scenario, State,
    };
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
        wallets: Wallets,
        roster: Roster,
        mut control: Control,
    ) {
        let landlord = landlord_of(&actors, &row.view());
        settle_firm_rent(&config, &profiles, &mut row, &mut control.words);
        settle_household_rent(
            &config,
            &profiles,
            &mut row,
            &landlord,
            &actors,
            &wallets,
            &roster,
            &mut control.words,
        );
    }

    fn collect_rent(workgroup: u32, scenario: &Scenario, initial: &State) -> Result<State> {
        let device = device(workgroup)?;
        let config = Configured::new(&device, scenario, initial);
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

    #[test]
    fn a_group_keeps_homes_for_as_many_as_it_can_pay_for_on_gpu() -> Result<()> {
        struct Holders {
            people: u32,
            each: u32,
        }
        struct Tenants {
            housing: HousingState,
            holders: [Holders; 2],
            arrears: u64,
            housed: u64,
            owed: u64,
            leaving: u64,
            next_housing: HousingState,
        }
        const RENT: u64 = 100;
        const PEOPLE: u64 = 10;
        const WORKERS: u64 = 5;
        let holding = |(people, each)| Holders { people, each };
        let groups = [
            Tenants {
                housing: HousingState::Housed,
                holders: [(4, 100), (6, 100)].map(holding),
                arrears: 0,
                housed: 10,
                owed: 0,
                leaving: 0,
                next_housing: HousingState::Housed,
            },
            Tenants {
                housing: HousingState::Housed,
                holders: [(4, 10), (6, 100)].map(holding),
                arrears: 0,
                housed: 6,
                owed: 360,
                leaving: 0,
                next_housing: HousingState::Housed,
            },
            Tenants {
                housing: HousingState::Homeless,
                holders: [(5, 8), (5, 120)].map(holding),
                arrears: 200,
                housed: 5,
                owed: 100,
                leaving: 0,
                next_housing: HousingState::Housed,
            },
            Tenants {
                housing: HousingState::Housed,
                holders: [(9, 10), (1, 9)].map(holding),
                arrears: 0,
                housed: 0,
                owed: 901,
                leaving: 0,
                next_housing: HousingState::Homeless,
            },
        ];
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut initial = scenario.initial()?;
        let landlord = (0..initial.actors.len())
            .find(|&row| initial.actors.kind(row) == ActorKind::Firm(Good::Housing))
            .context("a town has a landlord")?;
        initial.set(Field::Price, landlord, RENT);
        for (row, group) in groups.iter().enumerate() {
            let layers = group.holders.iter().flat_map(|holders| {
                let root = f64::from(holders.each).sqrt() * 65_536.0;
                [
                    holders.people,
                    holders.people * holders.each,
                    0,
                    root as u32,
                ]
            });
            let wallet = std::iter::once(0).chain(layers).chain(std::iter::repeat(0));
            initial.purses[row * PURSE_WORDS..][..PURSE_WORDS]
                .iter_mut()
                .zip(wallet)
                .for_each(|(word, value)| *word = value);
            let cash = group
                .holders
                .iter()
                .map(|holders| u64::from(holders.people * holders.each))
                .sum();
            for (field, value) in [
                (Field::LandPlots, 0),
                (Field::LivingMembers, PEOPLE),
                (Field::EligibleWorkers, WORKERS),
                (Field::FoodPrice, 0),
                (Field::Landlord, landlord as u64 + 1),
                (Field::HousingAvailable, PEOPLE),
                (Field::HousingStatus, group.housing as u64),
                (Field::Cash, cash),
                (Field::RentArrears, group.arrears),
            ] {
                initial.set(field, row, value);
            }
        }
        let actual = collect_rent(64, &scenario, &initial)?;
        for (row, group) in groups.iter().enumerate() {
            for (field, value) in [
                (Field::HousingAvailable, group.housed),
                (Field::RentArrears, group.owed),
                (Field::PartingWorkers, group.leaving),
                (Field::HousingStatus, group.next_housing as u64),
            ] {
                assert_eq!(actual.get(field, row), value, "{field:?} of group {row}");
            }
        }
        Ok(())
    }
}
