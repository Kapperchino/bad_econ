use crate::households;
use crate::market::eligibility::{Marketplace, Trader};
use crate::*;
use bad_econ_core::{
    list::{List, Listed, Listing},
    record, system,
    system::Clock,
    table::{Reading, Ref},
};
use bad_econ_domain::{Economy, MOVING_FARE, codes::word_codes, enterprise::FoodAccess};
use bad_econ_world::{
    business::{household_seller, merchant, shift_minutes},
    tables::{Actor, ActorRow, ActorView, Actors, Firms, LaterActor},
};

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

#[derive(CubeType)]
pub struct Traders<'a> {
    pub tables: &'a MarketTables,
    pub config: &'a EconomyConfig,
    pub profiles: &'a Profiles<Reading>,
    pub actors: &'a Actors,
    pub retail: &'a Firms,
    pub listed: &'a FirmsByCell,
}

#[cube]
impl<'a> Traders<'a> {
    pub fn new(
        tables: &'a MarketTables,
        config: &'a EconomyConfig,
        profiles: &'a Profiles<Reading>,
        actors: &'a Actors,
        retail: &'a Firms,
        listed: &'a FirmsByCell,
    ) -> Self {
        Traders::<'a> {
            tables,
            config,
            profiles,
            actors,
            retail,
            listed,
        }
    }

    pub fn at(&self, row: u32) -> ActorView {
        self.actors.at(Ref::<Actor>::new(row))
    }

    pub fn live(&self, row: u32) -> ActorView {
        self.actors.live(Ref::<Actor>::new(row))
    }

    pub fn location(&self, row: u32) -> Location {
        self.profiles.at(Ref::new(row)).location()
    }

    fn quoting(&self, actor: ActorView) -> Trader {
        Trader {
            retail: self.retail.of(actor.id()),
            actor,
        }
    }

    fn market(&self) -> Marketplace<'a> {
        Marketplace::new(self.tables, self.config, self.profiles)
    }
}

#[cube]
impl LocalNeeds {
    fn around(traders: &Traders<'_>, site: &ActorView, day: u32) -> LocalNeeds {
        let config = traders.config;
        let profiles = traders.profiles;
        let destination = site.id().row();
        let destination_at = profiles.at(Ref::beside(site.id())).location();
        let market = traders.market();
        let length = traders.listed.total();
        let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
        let mut needs = LocalNeeds {
            bread: comptime!(PRICE_LIMIT) + 1,
            coal: 2 * comptime!(PRICE_LIMIT) + 1,
            wood: comptime!(PRICE_LIMIT) + 1,
        };
        for sample in 0..samples {
            let offset = sample_offset(sample, length, samples);
            let row = traders
                .listed
                .listed((offset + day + destination) % length)
                .row();
            let seller = traders.quoting(traders.at(row));
            let output = profiles.at(Ref::new(row)).kind().bits();
            let dealer = merchant(&seller.actor);
            #[unroll]
            for good in [Good::Bread as u32, Good::Coal as u32, Good::Wood as u32] {
                let relevant =
                    household_seller(config, &seller.actor) && (output == good || dealer);
                if relevant {
                    let trip = destination_at.distance(&traders.location(row));
                    let available = seller
                        .actor
                        .code::<EnterpriseState>()
                        .before(EnterpriseState::Liquidating)
                        && trip <= config.search_radius
                        && eligibility::offers(&market, &seller, good);
                    let price = pricing::posted_price(profiles, &seller, good);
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
    site: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    retail: Firms,
    tables: MarketTables,
    firms: FirmsByCell,
    clock: Clock,
    mut needs: Listing<SiteNeeds>,
) {
    if comptime!(config.home_production == HomeProduction::Available)
        && !profiles.at(Ref::beside(site.id())).kind().is_household()
    {
        let traders = Traders::new(&tables, &config, &profiles, &actors, &retail, &firms);
        needs.list(LocalNeeds::around(&traders, &site.view(), clock.day()));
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
    traders: &Traders<'_>,
    needs: &Listed<SiteNeeds>,
    household: &ActorView,
    day: u32,
) -> u32 {
    let config = traders.config;
    let profiles = traders.profiles;
    let actors = traders.actors;
    let row = household.id().row();
    let consumers = households::consumers(config, household);
    let length = traders.listed.total();
    let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
    let employer = household.employer().extract(LOW_WORD);
    let plots = household.land_plots().extract(LOW_WORD);
    let rural = plots > 0;
    let expected = divide(household.income_forecast(), POLICY_SCALE);
    let rent = times32(rent::current_quote(config, actors, household), consumers);
    let bread_budget = select(
        rural,
        household.food_price().extract(LOW_WORD),
        config.minimum_price,
    );
    let nutrition = household.nutrition_need().extract(LOW_WORD);
    let minimum_daily = plus(times32(nutrition, bread_budget), rent).value;
    let posted = household.medical_officers().extract(LOW_WORD) > 0;
    let household_at = profiles.at(Ref::beside(household.id())).location();
    let workplace_at = traders.location(assigned_row(employer));
    let commutes = employer > 0 && household_at.distance(&workplace_at) <= config.commute_speed;
    let nearby = posted || commutes;
    let scheduled = (day + row).is_multiple_of(REVIEW_DAYS);
    let cultivation = CheckedTicks::ceiling_ratio(
        times32(plots, config.home.annual_yield_per_plot),
        config.home.cultivation_minutes,
        max(farming::CropCalendar::new(config).on(day).growing_days, 1),
    )
    .value;
    let remaining = positive(household.household_budget(), household.hours());
    let displaced = lt(remaining, cultivation);
    let needed = select(rural, scheduled && displaced, !nearby);
    let sustainable = !rural || (employer > 0 && lt(minimum_daily, expected));
    let fee = select(nearby, 0u32, MOVING_FARE);
    let funded = !lt(household.cash(), ticks(fee, 0));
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
        nutrition,
        heat: household.heating_need().extract(LOW_WORD),
        consumers,
        bread_budget,
        cash: household.cash(),
    };
    let mut target = 0u32;
    let mut earnings = zero();
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    for sample in 0..reviews {
        let offset = sample_offset(sample, length, samples);
        let site = select(
            employer > 0,
            assigned_row(employer),
            traders.listed.listed((offset + day + row) % length).row(),
        );
        let firm = traders.at(site);
        let good = profiles.at(Ref::new(site)).kind().bits();
        let slots = firm.slots().extract(LOW_WORD);
        let shifts = match comptime!(config.household_members) {
            HouseholdMembers::Multiple => select(
                employer > 0,
                household.employed().extract(LOW_WORD),
                min(households::team(config, household), slots),
            ),
            HouseholdMembers::Single => u32::new(1),
        };
        let paid = times32(
            firm.wage().extract(LOW_WORD),
            shift_minutes(config, &firm) * shifts,
        );
        let trip = household_at.distance(&traders.location(site));
        let hiring = select(employer > 0, employer == site + 1, slots > 0);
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
            && firm
                .code::<EnterpriseState>()
                .is(EnterpriseState::Operating)
            && !lt(firm.cash(), paid);
        let relocation = mover.relocation(
            config,
            &needs.at(site - config.first_firm),
            rent::current_quote(config, actors, &firm),
            trip,
        );
        let income = select(rural, minimum(paid, expected), paid);
        let preferable = lt(earnings, paid) || (equal(earnings, paid) && trip < nearest);
        if available && mover.affords(&relocation, income) && preferable {
            target = site + 1;
            earnings = paid;
            nearest = trip;
        }
    }
    target
}

#[cube]
pub fn plan_move(
    traders: &Traders<'_>,
    needs: &Listed<SiteNeeds>,
    household: &mut ActorRow,
    day: u32,
) {
    let config = traders.config;
    let profiles = traders.profiles;
    let row = household.id().row();
    let needs_food = household.shortage().extract(LOW_WORD) > 0
        && household.code::<FoodAccess>().is(FoodAccess::MissingSupply);
    let idle = household.employed().extract(LOW_WORD) == 0;
    let landless = household.land_plots().extract(LOW_WORD) == 0;
    let settled = household.move_due().extract(LOW_WORD) == 0;
    let alive = household.living_members().extract(LOW_WORD) > 0;
    let mut target = 0u32;
    if comptime!(config.economy == Economy::Industrial) && settled && alive {
        target = work_target(traders, needs, &household.view(), day);
    }
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    let market = traders.market();
    if target == 0 && needs_food && idle && landless && settled && alive {
        let household_at = profiles.at(Ref::beside(household.id())).location();
        for sample in 0..16u32 {
            let candidate = (row + day * 17 + sample * 31) % config.actors;
            let seller = traders.quoting(traders.live(candidate));
            let receiving = !profiles.at(Ref::new(candidate)).kind().is_household()
                || seller.actor.living_members().extract(LOW_WORD) > 0;
            let accessible = receiving
                && household_seller(config, &seller.actor)
                && eligibility::offers(&market, &seller, good_word(Good::Bread));
            let trip = household_at.distance(&traders.location(candidate));
            let days = max(ceildiv(trip, config.shipment_speed), 1) + config.coverage;
            let food = times32(
                household.food_need().extract(LOW_WORD),
                seller.actor.price().extract(LOW_WORD),
            );
            let moving_budget = plus(ticks(MOVING_FARE, 0), times(food, days).value).value;
            let affordable = !lt(household.cash(), moving_budget);
            if accessible && affordable && candidate != row && trip < nearest {
                target = candidate + 1;
                nearest = trip;
            }
        }
    }
    household.set_move_target(ticks(target, 0));
}
