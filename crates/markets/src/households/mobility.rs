use crate::households;
use crate::market::{
    eligibility::{Marketplace, Trader},
    search::quotes::QuoteSamples,
};
use crate::*;
use bad_econ_compute::{gpu::random::mix, storage::codes::Code};
use bad_econ_core::{
    list::{List, Listed, Listing, Packed},
    record, system,
    system::{Clock, RowId},
    table::{Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::{Economy, MOVING_FARE, Parting, codes::word_codes, enterprise::FoodAccess};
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
        let samples = QuoteSamples::new(traders.listed.total(), day + destination);
        let mut needs = LocalNeeds {
            bread: comptime!(PRICE_LIMIT) + 1,
            coal: 2 * comptime!(PRICE_LIMIT) + 1,
            wood: comptime!(PRICE_LIMIT) + 1,
        };
        for sample in 0..samples.count() {
            let row = traders.listed.listed(samples.member(sample)).row();
            let seller = traders.quoting(traders.at(row));
            let output = profiles.at(Ref::new(row)).kind().bits();
            let dealer = merchant(&seller.actor);
            #[unroll]
            for good in [Good::Bread as u32, Good::Coal as u32, Good::Wood as u32] {
                let relevant =
                    household_seller(config, &seller.actor) && (output == good || dealer);
                if relevant {
                    let trip = destination_at.distance(&traders.location(row));
                    let available = eligibility::trading(&seller.actor)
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

#[derive(CubeType)]
struct Opening {
    site: u32,
    party: u32,
}

#[cube]
impl Opening {
    fn nowhere(crew: u32) -> Self {
        Opening {
            site: 0u32,
            party: crew,
        }
    }
}

#[derive(CubeType)]
struct WorkPlan {
    review: Code<WorkReview>,
    employer: u32,
    rural: bool,
    expected: Ticks,
    mover: Mover,
}

#[cube]
impl WorkPlan {
    fn of(traders: &Traders<'_>, household: &ActorView, day: u32) -> WorkPlan {
        let config = traders.config;
        let profiles = traders.profiles;
        let actors = traders.actors;
        let row = household.id().row();
        let consumers = households::consumers(config, household);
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
        WorkPlan {
            review,
            employer,
            rural,
            expected,
            mover: Mover {
                nutrition,
                heat: household.heating_need().extract(LOW_WORD),
                consumers,
                bread_budget,
                cash: household.cash(),
            },
        }
    }
}

#[cube]
fn work_opening(
    traders: &Traders<'_>,
    needs: &Listed<SiteNeeds>,
    household: &ActorView,
    day: u32,
) -> Opening {
    let config = traders.config;
    let profiles = traders.profiles;
    let actors = traders.actors;
    let row = household.id().row();
    let samples = QuoteSamples::new(traders.listed.total(), day + row);
    let household_at = profiles.at(Ref::beside(household.id())).location();
    let WorkPlan {
        review,
        employer,
        rural,
        expected,
        mover,
    } = WorkPlan::of(traders, household, day);
    let reviews = match review.bits() {
        WorkReview::INACTIVE_WORD => 0u32,
        WorkReview::EMPLOYER_WORD => 1u32,
        _ => samples.count(),
    };
    let crew = households::team(config, household);
    let mut opening = Opening::nowhere(crew);
    let mut earnings = zero();
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    for sample in 0..reviews {
        let site = select(
            employer > 0,
            assigned_row(employer),
            traders.listed.listed(samples.member(sample)).row(),
        );
        let firm = traders.at(site);
        let good = profiles.at(Ref::new(site)).kind().bits();
        let slots = firm.slots().extract(LOW_WORD);
        let shifts = match comptime!(config.household_members) {
            HouseholdMembers::Multiple => select(
                employer > 0,
                household.employed().extract(LOW_WORD),
                min(crew, slots),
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
            && eligibility::operating(&firm)
            && !lt(firm.cash(), paid);
        let relocation = mover.relocation(
            config,
            &needs.at(site - config.first_firm),
            rent::current_quote(config, actors, &firm),
            trip,
        );
        let earned = ratio(paid, crew, max(shifts, 1)).value;
        let income = select(rural, minimum(paid, expected), earned);
        let preferable = lt(earnings, paid) || (equal(earnings, paid) && trip < nearest);
        if available && mover.affords(&relocation, income) && preferable {
            opening.site = site + 1;
            opening.party = shifts;
            earnings = paid;
            nearest = trip;
        }
    }
    opening
}

#[cube]
fn food_opening(traders: &Traders<'_>, household: &ActorView, day: u32) -> u32 {
    let config = traders.config;
    let profiles = traders.profiles;
    let row = household.id().row();
    let market = traders.market();
    let household_at = profiles.at(Ref::beside(household.id())).location();
    let mut target = 0u32;
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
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
    target
}

#[record]
pub struct Restless {
    household: u32,
}

pub struct Movers;

impl List for Movers {
    type Row = Restless;
}

#[record]
pub struct Venture {
    household: u32,
    site: u32,
    party: u32,
}

pub struct Ventures;

impl List for Ventures {
    type Row = Venture;
}

pub struct Callers;

impl Tally for Callers {
    type By = Actor;
}

#[cube]
fn called(slots: u32, callers: Ticks, draw: u32) -> bool {
    let callers = min(native(callers), u64::new(comptime!(i64::from(u32::MAX))));
    let turn = (u64::cast_from(draw) * callers) >> comptime!(u64::from(u32::BITS));
    turn < u64::cast_from(slots)
}

#[cube]
fn set_out(household: &mut ActorRow, opening: &Opening, crew: u32) {
    let idle = Restlessness::of(&household.view()).idle;
    let together = opening.party >= crew;
    household.set_move_target(ticks(select(together, opening.site, 0), 0));
    if !together && equal(household.parting_workers(), zero()) {
        household.set_parting_workers(ticks(
            select(idle, opening.party, crew - min(opening.party, crew)),
            0,
        ));
        household.set_code(Code::<Parting>::select(
            idle,
            Code::<Parting>::of(Parting::Migrating),
            Code::<Parting>::of(Parting::Unhired),
        ));
    }
}

#[derive(CubeType)]
struct Restlessness {
    settled: bool,
    hungry: bool,
    idle: bool,
}

#[cube]
impl Restlessness {
    fn of(household: &ActorView) -> Restlessness {
        let landless = household.land_plots().extract(LOW_WORD) == 0;
        Restlessness {
            settled: household.move_due().extract(LOW_WORD) == 0
                && household.living_members().extract(LOW_WORD) > 0,
            hungry: landless
                && household.shortage().extract(LOW_WORD) > 0
                && household.code::<FoodAccess>().is(FoodAccess::MissingSupply),
            idle: household.employed().extract(LOW_WORD) == 0,
        }
    }
}

#[system(over = Actor)]
pub fn list_movers(
    mut household: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    retail: Firms,
    tables: MarketTables,
    firms: FirmsByCell,
    clock: Clock,
    mut movers: Listing<Movers>,
) {
    if comptime!(config.home_production == HomeProduction::Available)
        && profiles
            .at(Ref::beside(household.id()))
            .kind()
            .is_household()
    {
        household.set_move_target(zero());
        let restlessness = Restlessness::of(&household.view());
        let mut moving = restlessness.hungry && restlessness.idle;
        if comptime!(config.economy == Economy::Industrial) {
            let traders = Traders::new(&tables, &config, &profiles, &actors, &retail, &firms);
            let plan = WorkPlan::of(&traders, &household.view(), clock.day());
            moving = moving || plan.review.is_not(WorkReview::Inactive);
        }
        if restlessness.settled && moving {
            movers.list(Restless {
                household: household.id().row(),
            });
        }
    }
}

#[system(over = Listed<Packed<Movers>>)]
pub fn plan_moves(
    id: RowId,
    movers: Packed<Movers>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    retail: Firms,
    tables: MarketTables,
    firms: FirmsByCell,
    needs: Listed<SiteNeeds>,
    clock: Clock,
    mut ventures: Listing<Ventures>,
    mut callers: Post<Callers>,
) {
    if id.row < movers.count() {
        let row = movers.at(id.row).household;
        let mut household = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(row)));
        let traders = Traders::new(&tables, &config, &profiles, &actors, &retail, &firms);
        let day = clock.day();
        let crew = households::team(&config, &household.view());
        let Restlessness { hungry, idle, .. } = Restlessness::of(&household.view());
        let mut opening = Opening::nowhere(crew);
        if comptime!(config.economy == Economy::Industrial) {
            let found = work_opening(&traders, &needs, &household.view(), day);
            opening.site = found.site;
            opening.party = found.party;
        }
        let applies = opening.site > 0 && equal(household.employer(), zero());
        if applies {
            ventures.list(Venture {
                household: row,
                site: opening.site,
                party: opening.party,
            });
            callers.post_amount(assigned_row(opening.site), ticks(opening.party, 0));
        }
        if opening.site == 0 && hungry && idle {
            opening.site = food_opening(&traders, &household.view(), day);
        }
        if !applies {
            set_out(&mut household, &opening, crew);
        }
    }
}

#[system(over = Listed<Ventures>)]
pub fn follow_openings(
    id: RowId,
    ventures: Listed<Ventures>,
    callers: Sums<Callers>,
    config: EconomyConfig,
    actors: Actors,
    clock: Clock,
) {
    if ventures.holds(id.row) {
        let Venture {
            household,
            site,
            party,
        } = ventures.at(id.row);
        let firm = assigned_row(site);
        let slots = actors.at(Ref::<Actor>::new(firm)).slots();
        let draw = mix(household ^ mix(clock.day()));
        if called(slots.extract(LOW_WORD), callers.amount(firm), draw) {
            let row = Ref::<Actor>::new(household);
            let mut household = actors.claim(Unique::<Actor>::assume(row));
            let crew = households::team(&config, &household.view());
            set_out(&mut household, &Opening { site, party }, crew);
        }
    }
}
