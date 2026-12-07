use crate::domain::{Economy, MOVING_FARE, codes::word_codes, enterprise::FoodAccess};
use crate::simulation::economy::*;
use crate::simulation::storage::rows::{RecordView, RecordViewMut, word_layout};

word_codes! {
    #[derive(Clone, Copy)]
    enum WorkReview {
        Inactive = 0 => INACTIVE_WORD,
        Employer = 1 => EMPLOYER_WORD,
        Vacancies = 2,
    }
}

word_layout!(LocalNeedsRecord {
    bread: u32 => BREAD,
    coal: u32 => COAL,
    wood: u32 => WOOD,
});

#[derive(CubeType)]
struct LocalNeeds {
    bread: u32,
    coal: u32,
    wood: u32,
}

#[cube]
fn local_needs_base(config: &EconomyConfig, destination: u32) -> usize {
    (4 * config.actors + comptime!(LocalNeedsRecord::WORDS as u32) * destination) as usize
}

#[cube]
fn sample_offset(sample: u32, length: u32, samples: u32) -> u32 {
    sample * (length / samples) + sample * (length % samples) / samples
}

#[cube]
impl LocalNeeds {
    fn cached(quotes: &Words, config: &EconomyConfig, destination: u32) -> Self {
        let record = RecordView::at(quotes, local_needs_base(config, destination));
        LocalNeeds {
            bread: record.number(LocalNeedsRecord::BREAD),
            coal: record.number(LocalNeedsRecord::COAL),
            wood: record.number(LocalNeedsRecord::WOOD),
        }
    }

    fn store(&self, quotes: &mut Words, config: &EconomyConfig, destination: u32) {
        let mut record = RecordViewMut::at(quotes, local_needs_base(config, destination));
        record.set_number(LocalNeedsRecord::BREAD, self.bread);
        record.set_number(LocalNeedsRecord::COAL, self.coal);
        record.set_number(LocalNeedsRecord::WOOD, self.wood);
    }

    fn new(
        tables: &MarketTables,
        economy: &mut EconomyView<'_>,
        spatial: &Words,
        destination: u32,
        day: u32,
    ) -> Self {
        let config = economy.ledger.config;
        let sites = SpatialView::new(spatial, config);
        let length = sites.firm_count();
        let firms = sites.firms();
        let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
        let mut needs = LocalNeeds {
            bread: config.maximum_price + 1,
            coal: 2 * config.maximum_price + 1,
            wood: config.maximum_price + 1,
        };
        for sample in 0..samples {
            let offset = sample_offset(sample, length, samples);
            let seller = firms.get((offset + day + destination) % length);
            let output = economy.actors.kind(seller).bits();
            let dealer = pricing::merchant(&economy.ledger, seller);
            #[unroll]
            for good in [Good::Bread as u32, Good::Coal as u32, Good::Wood as u32] {
                let relevant = pricing::household_seller(&economy.ledger, seller)
                    && (output == good || dealer);
                if relevant {
                    let trip = economy.actors.distance(destination, seller);
                    let available = economy
                        .ledger
                        .code::<EnterpriseState>(seller)
                        .before(EnterpriseState::Liquidating)
                        && trip <= config.search_radius
                        && eligibility::offers(tables, &*economy, seller, good);
                    let terms =
                        eligibility::TradeFields::new(&economy.actors, config, seller, good);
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

#[cube]
pub(crate) fn prepare_quotes(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    quotes: &mut Words,
    day: u32,
    members: &Members,
) {
    let config = economy.ledger.config;
    let member = members.item;
    let sites = SpatialView::new(spatial, config);
    if comptime!(config.home_production == HomeProduction::Available) && member < sites.firm_count()
    {
        let destination = sites.firm(member);
        LocalNeeds::new(tables, economy, spatial, destination, day).store(
            quotes,
            config,
            destination,
        );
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
            supplied: needs.bread <= config.maximum_price
                && (self.heat == 0 || min(needs.coal, needs.wood) <= config.maximum_price),
        }
    }

    fn affords(&self, relocation: &Relocation, income: Ticks) -> bool {
        relocation.supplied && !lt(self.cash, relocation.budget) && lt(relocation.daily, income)
    }
}

#[allow(
    clippy::manual_is_multiple_of,
    reason = "CubeCL lowers explicit integer remainder"
)]
#[cube]
fn work_target(
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    quotes: &Words,
    household: u32,
    day: u32,
) -> u32 {
    let config = economy.ledger.config;
    let sites = SpatialView::new(spatial, config);
    let length = sites.firm_count();
    let firms = sites.firms();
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
    let nearby = employer > 0
        && economy.actors.distance(household, assigned_row(employer)) <= config.commute_speed;
    let scheduled = (day + household) % REVIEW_DAYS == 0;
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
            firms.get((offset + day + household) % length),
        );
        let good = economy.actors.kind(firm).bits();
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
            economy.ledger.number(Field::LaborMinutes, firm) * shifts,
        );
        let trip = economy.actors.distance(household, firm);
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
        let needs = LocalNeeds::cached(quotes, config, firm);
        let relocation = mover.relocation(
            config,
            &needs,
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
pub(crate) fn plan_move(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    quotes: &Words,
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
        target = work_target(economy, spatial, quotes, household, day);
    }
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    if target == 0 && needs_food && idle && landless && settled && alive {
        for sample in 0..16u32 {
            let candidate = (household + day * 17 + sample * 31) % config.actors;
            let receiving = !economy.actors.kind(candidate).is_household()
                || economy.ledger.number(Field::LivingMembers, candidate) > 0;
            let accessible = receiving
                && pricing::household_seller(&economy.ledger, candidate)
                && eligibility::offers(tables, &*economy, candidate, good_word(Good::Bread));
            let trip = economy.actors.distance(household, candidate);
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
