use crate::households;
use crate::market::{
    eligibility::{Marketplace, Trader},
    search::quotes::{MaskWord, QUOTE_MASK_WORDS, QuoteSamples},
};
use crate::*;
use bad_econ_compute::{
    gpu::random::mix,
    storage::codes::{Code, code_word},
};
use bad_econ_core::{
    groups::binomial,
    list::{List, Listed, Listing, Packed},
    record, system,
    system::{Clock, RowId},
    table,
    table::{At, Reading, Ref, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::{Economy, MOVING_FARE, Parting, codes::word_codes, enterprise::FoodAccess};
use bad_econ_world::{
    business::{household_seller, merchant, shift_minutes},
    purses::Means,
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

word_codes! {
    #[derive(Clone, Copy)]
    enum Staffing {
        Shut = 0,
        Full = 1,
        Short = 2,
    }
}

#[derive(CubeType)]
struct LocalNeeds {
    bread: u32,
    coal: u32,
    wood: u32,
}

#[record]
pub struct Workplace {
    bread: u32,
    coal: u32,
    wood: u32,
    x: u32,
    y: u32,
    staffing: u32,
    slots: u32,
    wage: u32,
    shift: u32,
    rent: u32,
    cash: Ticks,
}

pub struct Workplaces;

impl List for Workplaces {
    type Row = Workplace;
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
        let destination = profiles.at(Ref::beside(site.id())).sequence();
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

#[cube]
impl Workplace {
    fn of(traders: &Traders<'_>, firm: &ActorView, day: u32) -> Workplace {
        let config = traders.config;
        let profile = traders.profiles.at(Ref::beside(firm.id()));
        let good = profile.kind().bits();
        let urban = good > 0
            && good != good_word(Good::Grain)
            && good != good_word(Good::Flax)
            && good != good_word(Good::Cotton)
            && good != good_word(Good::Dye)
            && good != good_word(Good::Housing)
            && good != good_word(Good::Railway);
        let slots = firm.slots().extract(LOW_WORD);
        let at = profile.location();
        let needs = LocalNeeds::around(traders, firm, day);
        Workplace {
            bread: needs.bread,
            coal: needs.coal,
            wood: needs.wood,
            x: at.x,
            y: at.y,
            staffing: Code::<Staffing>::select(
                urban && eligibility::operating(firm),
                Code::<Staffing>::select(
                    slots > 0,
                    Code::<Staffing>::of(Staffing::Short),
                    Code::<Staffing>::of(Staffing::Full),
                ),
                Code::<Staffing>::of(Staffing::Shut),
            )
            .bits(),
            slots,
            wage: firm.wage().extract(LOW_WORD),
            shift: shift_minutes(config, firm),
            rent: rent::current_quote(config, traders.actors, firm),
            cash: firm.cash(),
        }
    }

    fn trip(&self, household: &Location) -> u32 {
        household.distance(&Location::new(self.x, self.y))
    }
}

#[system(over = LaterActor)]
pub fn describe_workplaces(
    site: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    retail: Firms,
    tables: MarketTables,
    firms: FirmsByCell,
    clock: Clock,
    mut workplaces: Listing<Workplaces>,
) {
    if comptime!(config.home_production == HomeProduction::Available)
        && !profiles.at(Ref::beside(site.id())).kind().is_household()
    {
        let traders = Traders::new(&tables, &config, &profiles, &actors, &retail, &firms);
        workplaces.list(Workplace::of(&traders, &site.view(), clock.day()));
    }
}

#[table]
pub struct Survey {
    hiring: Indexed<MaskWord, u32>,
}

#[system(over = Survey)]
pub fn survey_openings(
    mut survey: SurveyRow,
    workplaces: Listed<Workplaces>,
    firms: FirmsByCell,
    config: EconomyConfig,
) {
    let rotation = survey.id().row();
    if comptime!(
        config.home_production == HomeProduction::Available
            && config.economy == Economy::Industrial
    ) && rotation < firms.total()
    {
        let samples = QuoteSamples::new(firms.total(), rotation);
        for word in 0..comptime!(QUOTE_MASK_WORDS) {
            let mut hiring = 0u32;
            for index in word * 32..min(samples.count(), word * 32 + 32) {
                let firm = firms.listed(samples.member(index)).row();
                let site = workplaces.at(firm - config.first_firm);
                let open = site.staffing == code_word::<Staffing>(Staffing::Short);
                hiring |= u32::cast_from(open) << (index % 32);
            }
            survey.set_hiring(At::<MaskWord>::new(word), hiring);
        }
    }
}

#[cube]
fn next_opening(
    surveys: &Surveys<Reading>,
    samples: &QuoteSamples,
    start: u32,
    employer: u32,
) -> u32 {
    let mut next = start;
    let rotation = samples.rotation();
    if employer == 0 && rotation < surveys.count() {
        let survey = surveys.at(Ref::<Survey>::new(rotation));
        let mut word = start / 32;
        let mut bits = 0u32;
        while bits == 0 && word * 32 < samples.count() {
            bits = survey.hiring(At::<MaskWord>::new(word));
            if word == start / 32 {
                bits &= u32::MAX << (start % 32);
            }
            word += 1;
        }
        next = select(
            bits == 0,
            samples.count(),
            (max(word, 1) - 1) * 32 + bits.trailing_zeros(),
        );
    }
    next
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
    fn relocation(&self, config: &EconomyConfig, workplace: &Workplace, trip: u32) -> Relocation {
        let food = times32(self.nutrition, max(self.bread_budget, workplace.bread));
        let fuel = minimum(
            times32(ceildiv(self.heat, 2), workplace.coal),
            times32(self.heat, workplace.wood),
        );
        let rent = times32(workplace.rent, self.consumers);
        let daily = plus(plus(food, fuel).value, rent).value;
        let travel = select(
            trip > config.commute_speed,
            max(ceildiv(trip, config.shipment_speed), 1),
            0u32,
        );
        let days = travel + config.coverage + config.ring;
        let fare = select(travel > 0, times32(self.consumers, MOVING_FARE), zero());
        Relocation {
            daily,
            budget: plus(times(daily, days).value, fare).value,
            supplied: workplace.bread <= comptime!(PRICE_LIMIT)
                && (self.heat == 0
                    || min(workplace.coal, workplace.wood) <= comptime!(PRICE_LIMIT)),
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
        let row = profiles.at(Ref::beside(household.id())).sequence();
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
        let fare = select(nearby, zero(), households::moving_fare(config, household));
        let funded = !lt(household.cash(), fare);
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
    workplaces: &Listed<Workplaces>,
    surveys: &Surveys<Reading>,
    means: &Means,
    household: &ActorView,
    day: u32,
) -> Opening {
    let config = traders.config;
    let profiles = traders.profiles;
    let row = profiles.at(Ref::beside(household.id())).sequence();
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
    let fortune = means.look(household);
    let mut opening = Opening::nowhere(crew);
    let mut earnings = zero();
    let mut nearest = u32::new(comptime!(i64::from(u32::MAX)));
    let mut sample = next_opening(surveys, &samples, 0, employer);
    while sample < reviews {
        let site = select(
            employer > 0,
            assigned_row(employer),
            traders.listed.listed(samples.member(sample)).row(),
        );
        let workplace = workplaces.at(site - config.first_firm);
        let shifts = match comptime!(config.household_members) {
            HouseholdMembers::Multiple => select(
                employer > 0,
                household.employed().extract(LOW_WORD),
                min(crew, workplace.slots),
            ),
            HouseholdMembers::Single => u32::new(1),
        };
        let paid = times32(workplace.wage, workplace.shift * shifts);
        let trip = workplace.trip(&household_at);
        let hiring = workplace.staffing == code_word::<Staffing>(Staffing::Short)
            && trip > config.commute_speed;
        let staying = workplace.staffing != code_word::<Staffing>(Staffing::Shut);
        let preferable = lt(earnings, paid) || (equal(earnings, paid) && trip < nearest);
        let available = select(employer > 0, staying, hiring) && !lt(workplace.cash, paid);
        if available && preferable {
            let earned = ratio(paid, crew, max(shifts, 1)).value;
            let income = select(rural, minimum(paid, expected), earned);
            let relocation = mover.relocation(config, &workplace, trip);
            let funded = fortune.saving(relocation.budget);
            let party = min(shifts, funded);
            if party > 0 && mover.affords(&relocation, income) {
                opening.site = site + 1;
                opening.party = party;
                earnings = paid;
                nearest = trip;
            }
        }
        sample = next_opening(surveys, &samples, sample + 1, employer);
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
    let subject = profiles.at(Ref::beside(household.id())).sequence();
    for sample in 0..16u32 {
        let candidate = (subject + day * 17 + sample * 31) % config.actors;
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
        let fare = households::moving_fare(config, household);
        let moving_budget = plus(fare, times(food, days).value).value;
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
    if !together && idle && equal(household.parting_workers(), zero()) {
        household.set_parting_workers(ticks(opening.party, 0));
        household.set_code(Code::<Parting>::of(Parting::Migrating));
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
    workplaces: Listed<Workplaces>,
    surveys: Surveys<Reading>,
    means: Means,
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
            let found = work_opening(
                &traders,
                &workplaces,
                &surveys,
                &means,
                &household.view(),
                day,
            );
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
    profiles: Profiles<Reading>,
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
        let subject = profiles.at(Ref::new(household)).sequence();
        let destination = profiles.at(Ref::new(firm)).sequence();
        let draw = mix(subject ^ mix(clock.day() ^ config.checkout_seed) ^ mix(destination));
        let accepted = if party > 1 {
            binomial::sample(party, native(slots), native(callers.amount(firm)), draw)
        } else {
            select(
                called(slots.extract(LOW_WORD), callers.amount(firm), draw),
                party,
                0u32,
            )
        };
        if accepted > 0 {
            let row = Ref::<Actor>::new(household);
            let mut household = actors.claim(Unique::<Actor>::assume(row));
            let crew = households::team(&config, &household.view());
            set_out(
                &mut household,
                &Opening {
                    site,
                    party: accepted,
                },
                crew,
            );
        }
    }
}
