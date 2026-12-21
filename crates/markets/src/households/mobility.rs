use crate::*;
use bad_econ_core::{
    list::{List, Listed, Listing},
    record, system,
    system::{Clock, RowId},
};
use bad_econ_domain::{Economy, MOVING_FARE, codes::word_codes, enterprise::FoodAccess};
use bad_econ_world::{host::Books, tables::LaterActor};

word_codes! {
    #[derive(Clone, Copy)]
    enum WorkReview {
        Inactive = 0 => INACTIVE_WORD,
        Employer = 1 => EMPLOYER_WORD,
        Vacancies = 2,
    }
}

#[record]
pub struct LocalNeeds {
    bread: u32,
    coal: u32,
    wood: u32,
}

pub struct SiteNeeds;

impl List for SiteNeeds {
    type Row = LocalNeeds;
}

#[cube]
fn sample_offset(sample: u32, length: u32, samples: u32) -> u32 {
    sample * (length / samples) + sample * (length % samples) / samples
}

#[cube]
impl LocalNeeds {
    fn around(
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        firms: &FirmsByCell,
        destination: u32,
        day: u32,
    ) -> LocalNeeds {
        let config = economy.ledger.config;
        let length = firms.total();
        let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
        let mut needs = LocalNeeds {
            bread: comptime!(PRICE_LIMIT) + 1,
            coal: 2 * comptime!(PRICE_LIMIT) + 1,
            wood: comptime!(PRICE_LIMIT) + 1,
        };
        for sample in 0..samples {
            let offset = sample_offset(sample, length, samples);
            let seller = firms.listed((offset + day + destination) % length).row();
            let output = economy.profiles.at(Ref::new(seller)).kind().bits();
            let dealer = pricing::merchant(&economy.ledger, seller);
            #[unroll]
            for good in [Good::Bread as u32, Good::Coal as u32, Good::Wood as u32] {
                let relevant = pricing::household_seller(&economy.ledger, seller)
                    && (output == good || dealer);
                if relevant {
                    let destination_at = economy.profiles.at(Ref::new(destination)).location();
                    let trip =
                        destination_at.distance(&economy.profiles.at(Ref::new(seller)).location());
                    let available = economy
                        .ledger
                        .code::<EnterpriseState>(seller)
                        .before(EnterpriseState::Liquidating)
                        && trip <= config.search_radius
                        && eligibility::offers(tables, economy, seller, good);
                    let terms =
                        eligibility::TradeFields::new(economy.profiles, config, seller, good);
                    let price = economy.ledger.number_at(terms.price, seller);
                    needs.bread = select(
                        available && price > 0 && good == good_word(Good::Bread),
                        min(needs.bread, price),
                        needs.bread,
                    );
                    needs.coal = select(
                        available && price > 0 && good == good_word(Good::Coal),
                        min(needs.coal, price),
                        needs.coal,
                    );
                    needs.wood = select(
                        available && price > 0 && good == good_word(Good::Wood),
                        min(needs.wood, price),
                        needs.wood,
                    );
                }
            }
        }
        needs
    }
}

#[system(over = LaterActor)]
pub fn price_needs(
    id: RowId,
    books: Books,
    tables: MarketTables,
    firms: FirmsByCell,
    clock: Clock,
    mut needs: Listing<SiteNeeds>,
) {
    let economy = EconomyView::of(&books);
    let site = books.later(id.row);
    if comptime!(books.config.home_production == HomeProduction::Available)
        && !economy.profiles.at(Ref::new(site)).kind().is_household()
    {
        needs.list(LocalNeeds::around(
            &tables,
            &economy,
            &firms,
            site,
            clock.day(),
        ));
    }
}

#[derive(CubeType)]
struct Mover {
    nutrition: u32,
    heat: u32,
    consumers: u32,
    bread_budget: u32,
    cash: Ticks,
}

#[derive(CubeType)]
struct Relocation {
    daily: Ticks,
    budget: Ticks,
    supplied: bool,
}

#[cube]
impl Mover {
    fn relocation(
        &self,
        config: &EconomyConfig,
        needs: &LocalNeeds,
        rent: u32,
        trip: u32,
    ) -> Relocation {
        let food = times32(self.nutrition, max(self.bread_budget, needs.bread));
        let fuel = minimum(
            times32(ceildiv(self.heat, 2), needs.coal),
            times32(self.heat, needs.wood),
        );
        let daily = plus(plus(food, fuel).value, times32(rent, self.consumers)).value;
        let travel = select(
            trip > config.commute_speed,
            max(ceildiv(trip, config.shipment_speed), 1),
            0u32,
        );
        let days = travel + config.coverage + config.ring;
        let fee = select(travel > 0, MOVING_FARE, 0u32);
        Relocation {
            daily,
            budget: plus(times(daily, days).value, ticks(fee, 0)).value,
            supplied: needs.bread <= comptime!(PRICE_LIMIT)
                && (self.heat == 0 || min(needs.coal, needs.wood) <= comptime!(PRICE_LIMIT)),
        }
    }

    fn affords(&self, relocation: &Relocation, income: Ticks) -> bool {
        relocation.supplied && !lt(self.cash, relocation.budget) && lt(relocation.daily, income)
    }
}

#[cube]
fn work_target(
    economy: &mut EconomyView<'_>,
    firms: &FirmsByCell,
    needs: &Listed<SiteNeeds>,
    household: u32,
    day: u32,
) -> u32 {
    let config = economy.ledger.config;
    let length = firms.total();
    let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
    let employer = economy.ledger.number(Field::Employer, household);
    let rural = economy.ledger.number(Field::LandPlots, household) > 0;
    let expected = divide(
        economy.ledger.value(Field::IncomeForecast, household),
        POLICY_SCALE,
    );
    let rent = times32(
        rent::household_quote(&economy.ledger, household),
        consumption::consumers(&economy.ledger, household),
    );
    let bread_budget = select(
        rural,
        economy.ledger.number(Field::FoodPrice, household),
        config.minimum_price,
    );
    let minimum_daily = plus(
        times32(
            economy.ledger.number(Field::NutritionNeed, household),
            bread_budget,
        ),
        rent,
    )
    .value;
    let posted = economy.ledger.number(Field::MedicalOfficers, household) > 0;
    let household_at = economy.profiles.at(Ref::new(household)).location();
    let workplace_at = economy
        .profiles
        .at(Ref::new(assigned_row(employer)))
        .location();
    let commutes = employer > 0 && household_at.distance(&workplace_at) <= config.commute_speed;
    let nearby = posted || commutes;
    let scheduled = (day + household).is_multiple_of(REVIEW_DAYS);
    let plots = economy.ledger.number(Field::LandPlots, household);
    let cultivation = CheckedTicks::ceiling_ratio(
        times32(plots, config.home.annual_yield_per_plot),
        config.home.cultivation_minutes,
        max(farming::CropCalendar::new(config).on(day).growing_days, 1),
    )
    .value;
    let remaining = positive(
        economy.ledger.value(Field::HouseholdBudget, household),
        economy.ledger.value(Field::Hours, household),
    );
    let displaced = lt(remaining, cultivation);
    let needed = select(rural, scheduled && displaced, !nearby);
    let sustainable = !rural || (employer > 0 && lt(minimum_daily, expected));
    let fee = select(nearby, 0u32, MOVING_FARE);
    let funded = !lt(economy.ledger.value(Field::Cash, household), ticks(fee, 0));
    let review = Code::<WorkReview>::select(
        needed && sustainable && funded,
        Code::<WorkReview>::select(
            employer > 0,
            Code::<WorkReview>::of(WorkReview::Employer),
            Code::<WorkReview>::of(WorkReview::Vacancies),
        ),
        Code::<WorkReview>::of(WorkReview::Inactive),
    );
    let reviews = match review.bits() {
        WorkReview::INACTIVE_WORD => 0u32,
        WorkReview::EMPLOYER_WORD => 1u32,
        _ => samples,
    };
    let mover = Mover {
        nutrition: economy.ledger.number(Field::NutritionNeed, household),
        heat: economy.ledger.number(Field::HeatingNeed, household),
        consumers: consumption::consumers(&economy.ledger, household),
        bread_budget,
        cash: economy.ledger.value(Field::Cash, household),
    };
    let mut target = 0u32;
    let mut earnings = zero();
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    for sample in 0..reviews {
        let offset = sample_offset(sample, length, samples);
        let firm = select(
            employer > 0,
            assigned_row(employer),
            firms.listed((offset + day + household) % length).row(),
        );
        let good = economy.profiles.at(Ref::new(firm)).kind().bits();
        let shifts = match comptime!(config.household_members) {
            HouseholdMembers::Multiple => select(
                employer > 0,
                economy.ledger.number(Field::Employed, household),
                min(
                    employment::team(&economy.ledger, household),
                    economy.ledger.number(Field::Slots, firm),
                ),
            ),
            HouseholdMembers::Single => u32::new(1),
        };
        let paid = times32(
            economy.ledger.number(Field::Wage, firm),
            firms::shift_minutes(&economy.ledger, firm) * shifts,
        );
        let household_at = economy.profiles.at(Ref::new(household)).location();
        let trip = household_at.distance(&economy.profiles.at(Ref::new(firm)).location());
        let hiring = select(
            employer > 0,
            employer == firm + 1,
            economy.ledger.number(Field::Slots, firm) > 0,
        );
        let urban = good > 0
            && good != good_word(Good::Grain)
            && good != good_word(Good::Flax)
            && good != good_word(Good::Cotton)
            && good != good_word(Good::Dye)
            && good != good_word(Good::Housing)
            && good != good_word(Good::Railway);
        let available = hiring
            && urban
            && (trip > config.commute_speed || review.is(WorkReview::Employer))
            && economy
                .ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
            && !lt(economy.ledger.value(Field::Cash, firm), paid);
        let relocation = mover.relocation(
            config,
            &needs.at(firm - config.first_firm),
            rent::household_quote(&economy.ledger, firm),
            trip,
        );
        let income = select(rural, minimum(paid, expected), paid);
        let preferable = lt(earnings, paid) || (equal(earnings, paid) && trip < nearest);
        if available && mover.affords(&relocation, income) && preferable {
            target = firm + 1;
            earnings = paid;
            nearest = trip;
        }
    }
    target
}

#[cube]
pub fn plan_move(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    firms: &FirmsByCell,
    needs: &Listed<SiteNeeds>,
    household: u32,
    day: u32,
) {
    let config = economy.ledger.config;
    let needs_food = economy.ledger.number(Field::Shortage, household) > 0
        && economy
            .ledger
            .code::<FoodAccess>(household)
            .is(FoodAccess::MissingSupply);
    let idle = economy.ledger.number(Field::Employed, household) == 0;
    let landless = economy.ledger.number(Field::LandPlots, household) == 0;
    let settled = economy.ledger.number(Field::MoveDue, household) == 0;
    let alive = economy.ledger.number(Field::LivingMembers, household) > 0;
    let mut target = 0u32;
    if comptime!(config.economy == Economy::Industrial) && settled && alive {
        target = work_target(economy, firms, needs, household, day);
    }
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    if target == 0 && needs_food && idle && landless && settled && alive {
        for sample in 0..16u32 {
            let candidate = (household + day * 17 + sample * 31) % config.actors;
            let receiving = !economy
                .profiles
                .at(Ref::new(candidate))
                .kind()
                .is_household()
                || economy.ledger.number(Field::LivingMembers, candidate) > 0;
            let accessible = receiving
                && pricing::household_seller(&economy.ledger, candidate)
                && eligibility::offers(tables, &*economy, candidate, good_word(Good::Bread));
            let household_at = economy.profiles.at(Ref::new(household)).location();
            let trip = household_at.distance(&economy.profiles.at(Ref::new(candidate)).location());
            let days = max(ceildiv(trip, config.shipment_speed), 1) + config.coverage;
            let food = times32(
                economy.ledger.number(Field::FoodNeed, household),
                economy.ledger.number(Field::Price, candidate),
            );
            let moving_budget = plus(ticks(MOVING_FARE, 0), times(food, days).value).value;
            let affordable = !lt(economy.ledger.value(Field::Cash, household), moving_budget);
            if accessible && affordable && candidate != household && trip < nearest {
                target = candidate + 1;
                nearest = trip;
            }
        }
    }
    economy
        .ledger
        .set_number(Field::MoveTarget, household, target);
}
