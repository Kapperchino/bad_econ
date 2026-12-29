use crate::habits::{Living, Purchases, Work, loss, union_loss};
use bad_econ_agents::households::{WorkerDay, daily_capacity};
use bad_econ_compute::gpu::random::mix;
use bad_econ_compute::storage::{
    codes::{Code, code_word},
    flags::{FaultFlags, KernelFaults},
    layout::{HIGH_WORD, LOW_WORD},
    words::*,
};
use bad_econ_core::{
    bundle, filter,
    groups::{Grouping, Regrouping, Role, Room},
    schedule::Gating,
    system,
    system::Clock,
    table::{At, Reading, Ref, Unique},
};
use bad_econ_domain::{
    AVERAGED_FIELDS, COMMON_FIELDS, Field, Good, Home, HousingState, Kinship, Parting,
    SHARED_FIELDS, enterprise::EstateStatus,
};
use bad_econ_markets::{
    households::consumption,
    market::{
        eligibility::{Marketplace, Trader},
        exchange::desks::capacity,
        pricing::offered_price,
    },
};
use bad_econ_world::{
    Location, MarketTables,
    business::{household_seller, merchant, shift_minutes},
    configuration::EconomyConfig,
    crews::{
        Berth, Roster, SEATS, SHARED_SEATS, mostly_organized, organized_workers, part_of,
        report_job, seated_workers, seats_wanted, share_crews, share_organized, union_members,
    },
    hardship::{COLD, HUNGER},
    host::Control,
    kinds::{Kind, KindExpand, good_word},
    lodgings::{LODGES, lodges_wanted, report_homes, share_homes},
    millers::{ROUNDS, mills_wanted, report_mill, share_mills},
    purses::{Departure, FuelPrices, Leavers, Means, Restock, Wallets},
    stock::{each_good, stock_with_transit},
    subsystem::Hosted,
    tables::{
        Actor, ActorRow, ActorView, Actors, Ages, Crew, FemaleAges, Firms, LedgerCell, Profiles,
        Settlements,
    },
    towns::HomeTowns,
    world::World,
};
use cubecl::prelude::*;

const AGE_BANDS: u32 = 5;
const FIRST_ADULTS: u32 = 2;
const RICHEST_SHARE: u32 = 10;

pub(crate) fn regrouping(world: &World) -> Regrouping {
    let config = world.scenario.config();
    let people = u32::try_from(world.metadata.initial_population).unwrap_or(u32::MAX);
    match (config.groups, &config.finance, &config.payroll) {
        (Some(groups), None, None) => match groups.vacancies(people) {
            0 => Regrouping::Never,
            reserve => {
                let actors = &world.metadata.actors;
                let rows = actors.len() - actors.firms();
                Regrouping::Daily(Room::new(reserve).limited(groups.get(), rows))
            }
        },
        _ => Regrouping::Never,
    }
}

pub(crate) fn people_moving<C: Hosted>(context: &C) -> Gating {
    match regrouping(context.economy()) {
        Regrouping::Never => Gating::Skip,
        Regrouping::Daily(_) => Gating::Run,
    }
}

#[bundle]
pub(crate) struct People {
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    roster: Roster,
    means: Means,
    tables: MarketTables,
    homes: HomeTowns,
    towns: Settlements,
    clock: Clock,
}

#[cube]
fn selection(config: &EconomyConfig, clock: &Clock, profiles: &Profiles<Reading>, row: u32) -> u32 {
    let id = profiles.at(Ref::new(row)).identity();
    let subject = mix(id.extract(LOW_WORD)) ^ id.extract(HIGH_WORD);
    mix(subject ^ mix(clock.day() ^ mix(config.checkout_seed)))
}

#[cube]
impl People {
    fn group(&self, row: u32) -> ActorView {
        self.actors.at(Ref::<Actor>::new(row))
    }

    fn living(&self, row: u32) -> Living {
        let group = self.group(row);
        Living::of(
            &group,
            jobless(&self.roster, &group),
            self.means.affected(row, comptime!(HUNGER)),
            self.means.affected(row, comptime!(COLD)),
        )
    }

    fn displaced_grain(&self, row: u32, first_town: u32, second_town: u32) -> f32 {
        let household = self.group(row);
        let mut displaced = 0.0f32;
        if first_town != second_town && !equal(household.land_plots(), zero()) {
            let stock = household.inventory(each_good(good_word(Good::Grain)));
            let unsold = positive(stock, household.grain_reserve());
            displaced =
                f32::cast_from(native(household.grain_sales())) + f32::cast_from(native(unsold));
        }
        displaced
    }

    fn prices(&self, group: &ActorView, price: u32, premium: u32) -> FuelPrices {
        let row = group.id().row();
        let shop = group.bread_shop().extract(LOW_WORD);
        let mut coal = self.tables.opening_price(good_word(Good::Coal) - 1);
        let mut wood = self.tables.opening_price(good_word(Good::Wood) - 1);
        let mut lumps = u64::cast_from(u64::MAX);
        let mut logs = u64::cast_from(u64::MAX);
        let mut room = u64::cast_from(u64::MAX);
        if shop > 0 {
            let seller = Trader::at(&self.actors, &self.firms, shop - 1);
            let home = self.profiles.at(Ref::new(row)).location();
            let site = self.profiles.at(Ref::new(shop - 1)).location();
            let market = Marketplace::new(&self.tables, &self.config, &self.profiles);
            let nearby = home.distance(&site) <= self.config.search_radius;
            let open = nearby && household_seller(&self.config, &seller.actor);
            lumps = native(seller.actor.inventory(each_good(good_word(Good::Coal))));
            logs = native(seller.actor.inventory(each_good(good_word(Good::Wood))));
            room = select(
                merchant(&seller.actor),
                native(capacity(&self.config, &seller.actor, &seller.retail)),
                u64::MAX,
            );
            coal = select(
                open,
                offered_price(&market, &seller, good_word(Good::Coal)),
                0,
            );
            wood = select(
                open,
                offered_price(&market, &seller, good_word(Good::Wood)),
                0,
            );
        }
        FuelPrices {
            coal: u64::cast_from(coal),
            wood: u64::cast_from(wood),
            lumps,
            logs,
            capacity: room,
            clothes: u64::cast_from(price),
            luxury: u64::cast_from(premium),
        }
    }

    fn purchases(&self, row: u32) -> Purchases {
        let group = self.group(row);
        let goal = consumption::savings_goal(&self.config, &self.actors, &group).value;
        let plan = consumption::savings_plan(&self.config, &group, goal);
        let fortune = self.means.look(&group);
        let clothes = good_word(Good::Clothes);
        let luxury = good_word(Good::LuxuryClothes);
        let price = max(self.tables.opening_price(clothes - 1), 1);
        let premium = max(self.tables.opening_price(luxury - 1), 1);
        let prices = self.prices(&group, price, premium);
        let heating = consumption::HeatingDemand::of(&self.config, &group).schedule(&self.config);
        let forecast = self
            .means
            .outlook(&group, &fortune, &plan, &heating, &prices);
        let replacements = positive(
            group.living_members(),
            stock_with_transit(&group, clothes).value,
        );
        let clothing =
            fortune.replacement_budget(replacements.extract(LOW_WORD), &forecast.buyers, price);
        let savers = forecast.luxury;
        let outlay = consumption::durable_outlay(&self.config, luxury, savers.spare).value;
        let desired = maximum(divide(outlay, premium), ticks(savers.members, 0));
        let wanted = positive(desired, stock_with_transit(&group, luxury).value);
        let bread = Restock {
            target: plan.target,
            cycle: divide(plan.target, 2),
        };
        let loaf = max(group.food_price().extract(LOW_WORD), 1);
        let budget = self
            .means
            .order(row, good_word(Good::Bread), &bread, plan.stock, loaf);
        let money = minimum(group.cash(), budget.power);
        Purchases {
            bread: native(minimum(budget.units, divide(money, loaf))),
            wood: forecast.wood,
            coal: forecast.coal,
            burned_coal: f32::cast_from(forecast.burned_coal),
            burned_wood: f32::cast_from(forecast.burned_wood),
            unmet: f32::cast_from(forecast.unmet),
            clothes: native(clothing.units),
            luxury: native(minimum(wanted, savers.units)),
        }
    }

    fn work(&self, row: u32, destination: &Location, capacity: u32) -> Work {
        let mut work = Work::none();
        #[comptime]
        if let ComptimeOption::Some(crews) = &self.roster.crews {
            let crew = crews.at(Ref::<Crew>::new(row));
            let home = self.profiles.at(Ref::new(row)).location();
            let before = daily_capacity(&self.config, self.group(row).fatigue().extract(LOW_WORD));
            for seat in 0..comptime!(SEATS) {
                let berth = Berth::at(&crew, seat);
                if berth.workers > 0 && berth.employer > 0 {
                    let employer = self.group(berth.employer - 1);
                    let site = self.profiles.at(Ref::beside(employer.id()));
                    let shift = shift_minutes(&self.config, &employer);
                    let original =
                        WorkerDay::at(&self.config, before, shift, home.distance(&site.location()));
                    let proposed = WorkerDay::at(
                        &self.config,
                        capacity,
                        shift,
                        destination.distance(&site.location()),
                    );
                    let lost = select(
                        original.feasible() && !proposed.feasible(),
                        berth.workers,
                        0,
                    );
                    work.employ(
                        &self.config,
                        &site.kind(),
                        &employer,
                        site.firms(),
                        berth.workers,
                        lost,
                    );
                }
            }
        }
        work
    }

    fn strain_of(&self, row: u32, reason: Code<Parting>, movers: u32) -> f32 {
        let group = self.group(row);
        let all = self.living(row);
        let crew = max(group.eligible_workers().extract(LOW_WORD), 1);
        let people = group.living_members().extract(LOW_WORD);
        let count = portion(people, movers, crew);
        let share = f32::cast_from(count) / max(all.people, 1.0f32);
        let mut leaving = all.part(share);
        let mut staying = all.part(1.0f32 - share);
        if reason.is(Parting::Jobless) || reason.is(Parting::Poorest) {
            let moved = self.means.departure(
                row,
                count,
                leavers(reason),
                selection(&self.config, &self.clock, &self.profiles, row),
            );
            leaving.cash = f32::cast_from(moved.cash);
            leaving.bread = f32::cast_from(moved.bread);
            leaving.income = f32::cast_from(moved.income)
                / comptime!(bad_econ_world::POLICY_SCALE as f32).runtime();
            leaving.hungry = f32::cast_from(moved.hungry);
            leaving.cold = f32::cast_from(moved.cold);
            leaving.fuel = 2.0f32 * f32::cast_from(moved.coal) + f32::cast_from(moved.wood);
            leaving.jobless = min(
                all.jobless,
                f32::cast_from(movers - min(movers, moved.working)),
            );
            staying.cash = max(all.cash - leaving.cash, 0.0f32);
            staying.bread = max(all.bread - leaving.bread, 0.0f32);
            staying.income = max(all.income - leaving.income, 0.0f32);
            staying.hungry = max(all.hungry - leaving.hungry, 0.0f32);
            staying.cold = max(all.cold - leaving.cold, 0.0f32);
            staying.fuel = max(all.fuel - leaving.fuel, 0.0f32);
            staying.jobless = all.jobless - leaving.jobless;
        }
        let split = select(
            reason.is(Parting::Organized),
            union_loss(&leaving, &staying),
            0.0f32,
        );
        select(
            movers > 0 && movers < crew,
            loss(&leaving, &staying) + split,
            0.0f32,
        )
    }

    fn division(&self, row: u32, reason: Code<Parting>, workers: u32) -> Division {
        Division {
            reason,
            workers,
            strain: self.strain_of(row, reason, workers),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Division {
    reason: Code<Parting>,
    workers: u32,
    strain: f32,
}

#[cube]
impl Division {
    fn or(&self, other: &Division) -> Division {
        let better = other.strain > self.strain;
        Division {
            reason: Code::<Parting>::select(better, other.reason, self.reason),
            workers: select(better, other.workers, self.workers),
            strain: max(self.strain, other.strain),
        }
    }
}

#[cube]
fn organized(roster: &Roster, group: &ActorView) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => 0u32.runtime(),
        ComptimeOption::Some(crews) => {
            organized_workers(&crews.at(Ref::<Crew>::new(group.id().row())))
        }
    }
}

#[cube]
fn jobless(roster: &Roster, group: &ActorView) -> u32 {
    let able = group.eligible_workers().extract(LOW_WORD);
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => able - min(able, group.employed().extract(LOW_WORD)),
        ComptimeOption::Some(crews) => {
            let crew = crews.at(Ref::<Crew>::new(group.id().row()));
            able - min(able, seated_workers(&crew))
        }
    }
}

#[cube]
impl Grouping for People {
    type Row = Actor;
    type Attribute = Kinship;

    fn role(people: &People, row: u32) -> Code<Role> {
        let group = people.actors.at(Ref::<Actor>::new(row));
        let household = people
            .profiles
            .at(Ref::beside(group.id()))
            .kind()
            .is_household();
        let whole = forced(&group) == 0 && settled(&group);
        let resting = Code::<Role>::select(
            vacant(&group),
            Code::<Role>::of(Role::Vacant),
            Code::<Role>::select(
                whole && unencumbered(&group),
                Code::<Role>::of(Role::Whole),
                Code::<Role>::of(Role::Apart),
            ),
        );
        let moving = Code::<Role>::select(
            leaves(&group),
            Code::<Role>::of(Role::Leaving),
            Code::<Role>::of(Role::Parting),
        );
        Code::<Role>::select(
            household,
            Code::<Role>::select(parts(&group), moving, resting),
            Code::<Role>::of(Role::Apart),
        )
    }

    fn compatible(people: &People, row: u32, other: u32) -> bool {
        #[comptime]
        match &people.roster.crews {
            ComptimeOption::None => true.runtime(),
            ComptimeOption::Some(crews) => {
                let own = crews.at(Ref::<Crew>::new(row));
                let others = crews.at(Ref::<Crew>::new(other));
                mostly_organized(&own) == mostly_organized(&others)
                    && seats_wanted(&own, &others) <= comptime!(SHARED_SEATS)
                    && lodges_wanted(&own, &others) <= comptime!(LODGES)
                    && mills_wanted(&own, &others) <= comptime!(ROUNDS)
            }
        }
    }

    fn place(people: &People, row: u32, turn: u32) -> f32 {
        let town = Self::value(people, row, Kinship::Town);
        let towns = f32::cast_from(max(people.towns.count(), 1));
        (f32::cast_from(town) + people.living(row).place(turn)) / towns
    }

    fn loss(people: &People, row: u32, other: u32) -> f32 {
        let own = people.living(row);
        let others = people.living(other);
        let home = people.profiles.at(Ref::new(row)).location();
        let destination = people.profiles.at(Ref::new(other)).location();
        let distance = home.distance(&destination);
        let days = f32::cast_from(distance) / f32::cast_from(max(people.config.shipment_speed, 1));
        let first = people.group(row);
        let second = people.group(other);
        let residents = first.living_members().extract(LOW_WORD);
        let arrivals = second.living_members().extract(LOW_WORD);
        let host = Location::new(
            select(residents >= arrivals, home.x, destination.x),
            select(residents >= arrivals, home.y, destination.y),
        );
        let fatigue = blend(
            first.fatigue().extract(LOW_WORD),
            residents,
            second.fatigue().extract(LOW_WORD),
            arrivals,
        );
        let capacity = daily_capacity(&people.config, fatigue);
        let jobs = people.work(row, &host, capacity);
        let rivals = people.work(other, &host, capacity);
        let orders = people.purchases(row);
        let other_orders = people.purchases(other);
        let moving = select(residents >= arrivals, other, row);
        loss(&own, &others)
            + jobs.loss(&own, &rivals, &others)
            + orders.loss(&people.config, &own, &other_orders, &others)
            + min(own.people, others.people) * days
            + people.displaced_grain(moving, people.homes.of(home), people.homes.of(destination))
    }

    fn strain(people: &People, row: u32) -> f32 {
        let group = people.group(row);
        let mut strain = 0.0f32;
        if divides(&group) {
            strain = people.strain_of(
                row,
                group.code::<Parting>(),
                group.parting_workers().extract(LOW_WORD),
            );
        }
        strain
    }

    fn members(people: &People, row: u32) -> u32 {
        let group = people.group(row);
        Movers::of(&group, forced(&group)).people
    }

    fn value(people: &People, row: u32, #[comptime] attribute: Kinship) -> u32 {
        let group = people.actors.at(Ref::<Actor>::new(row));
        match comptime!(attribute) {
            Kinship::Status => u32::cast_from(!equal(group.land_plots(), zero())),
            Kinship::Ability => u32::cast_from(
                group.eligible_workers().extract(LOW_WORD)
                    >= ceildiv(group.living_members().extract(LOW_WORD), 2),
            ),
            Kinship::Region => group.property_region().extract(LOW_WORD),
            Kinship::District => {
                let home = people.profiles.at(Ref::beside(group.id())).location();
                district(&people.config, home.y) * comptime!(Home::DISTRICTS)
                    + district(&people.config, home.x)
            }
            Kinship::Workplace => group.job().extract(LOW_WORD),
            Kinship::Landlord => select(
                parts_with(&group, Parting::Unhoused),
                0,
                group.landlord().extract(LOW_WORD),
            ),
            Kinship::Wealth => doublings(divide(
                group.cash(),
                max(group.living_members().extract(LOW_WORD), 1),
            )),
            Kinship::Town => people
                .homes
                .of(people.profiles.at(Ref::beside(group.id())).location()),
            Kinship::Contract
            | Kinship::FineWealth
            | Kinship::Home
            | Kinship::Age
            | Kinship::Sex => comptime!(0u32).runtime(),
        }
    }
}

#[cube]
fn district(config: &EconomyConfig, along: u32) -> u32 {
    along * comptime!(Home::DISTRICTS) / config.map_size
}

#[cube]
fn doublings(value: Ticks) -> u32 {
    let high = value.extract(HIGH_WORD);
    let low = value.extract(LOW_WORD);
    select(
        high > 0,
        2 * u32::BITS - high.leading_zeros(),
        u32::BITS - low.leading_zeros(),
    )
}

#[cube]
fn parts_with(group: &ActorView, #[comptime] reason: Parting) -> bool {
    !equal(group.parting_workers(), zero()) && group.code::<Parting>().is(reason)
}

#[derive(CubeType)]
struct Movers {
    seated: u32,
    workers: u32,
    crew: u32,
    people: u32,
    living: u32,
    taken: Departure,
    homes: u32,
}

#[derive(CubeType)]
struct Band {
    people: u32,
    women: u32,
    mothers: u32,
}

#[cube]
fn portion(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(quotient(
        u64::cast_from(amount) * u64::cast_from(part),
        u64::cast_from(max(whole, 1)),
    ))
}

#[cube]
impl Movers {
    fn of(group: &ActorView, parting: u32) -> Self {
        let crew = max(group.eligible_workers().extract(LOW_WORD), 1);
        let living = group.living_members().extract(LOW_WORD);
        let workers = select(parting > 0, min(parting, crew), crew);
        let founder = parts_with(group, Parting::Founder);
        let people = select(founder, 1, portion(living, workers, crew));
        let unhoused = parting > 0 && group.code::<Parting>().is(Parting::Unhoused);
        let housed = min(group.housing_available().extract(LOW_WORD), living);
        let homes = portion(housed, people, living);
        Movers {
            seated: select(parting > 0 && leaves(group), 0, workers),
            workers,
            crew,
            people,
            living,
            taken: Departure::empty(),
            homes: select(unhoused, 0, homes),
        }
    }

    fn adults(&self, group: &ActorView) -> u32 {
        let adults =
            group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
        portion(adults, self.workers, self.crew)
    }

    fn band(&self, group: &ActorView, band: u32, before: u32) -> Band {
        let ages = group.ages(At::<Ages>::new(band)).extract(LOW_WORD);
        let women = group
            .female_ages(At::<FemaleAges>::new(band))
            .extract(LOW_WORD);
        let people = portion(before + ages, self.workers, self.crew)
            - portion(before, self.workers, self.crew);
        let mothers = group.recovering_mothers().extract(LOW_WORD);
        let founder = parts_with(group, Parting::Founder);
        let first = u32::cast_from(before == 0 && ages > 0);
        let people = select(founder, first, people);
        let leaving = select(
            founder,
            min(first, u32::cast_from(women >= ages - min(ages, women))),
            portion(women, people, ages),
        );
        let recovering = select(
            founder,
            u32::cast_from(mothers > women - leaving),
            portion(mothers, leaving, women),
        );
        Band {
            people,
            women: leaving,
            mothers: select(band == comptime!(FIRST_ADULTS), recovering, 0),
        }
    }

    fn share(&self, amount: Ticks, faults: &mut KernelFaults) -> Ticks {
        ratio(amount, self.people, max(self.living, 1)).accumulate(faults)
    }

    fn share_of(
        &self,
        #[comptime] field: Field,
        amount: Ticks,
        faults: &mut KernelFaults,
    ) -> Ticks {
        match comptime!(field) {
            Field::Cash => narrowed(self.taken.cash),
            Field::RentArrears => narrowed(self.taken.arrears),
            Field::IncomeForecast => narrowed(self.taken.income),
            _ => self.share(amount, faults),
        }
    }

    fn goods(&self, good: u32, amount: Ticks, faults: &mut KernelFaults) -> Ticks {
        let shared = self.share(amount, faults);
        let stock = select(
            good == good_word(Good::Bread),
            narrowed(self.taken.bread),
            shared,
        );
        let stock = select(
            good == good_word(Good::Coal),
            narrowed(self.taken.coal),
            stock,
        );
        select(
            good == good_word(Good::Wood),
            narrowed(self.taken.wood),
            stock,
        )
    }
}

#[cube]
fn adults_first(turn: u32) -> u32 {
    (turn + comptime!(FIRST_ADULTS)) % comptime!(AGE_BANDS)
}

#[cube]
fn vacant(group: &ActorView) -> bool {
    equal(group.living_members(), zero())
        && group.estate_settled().extract(LOW_WORD)
            == code_word::<EstateStatus>(EstateStatus::Transferred)
        && equal(group.investment_firm(), zero())
        && equal(group.move_due(), zero())
        && equal(group.transit(), zero())
}

#[cube]
fn settled(group: &ActorView) -> bool {
    !equal(group.living_members(), zero())
        && equal(group.move_due(), zero())
        && equal(group.split_person(), zero())
}

#[cube]
fn parts(group: &ActorView) -> bool {
    let movers = Movers::of(group, forced(group));
    let leaving = movers.adults(group);
    let adults = group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
    let officers = group.medical_officers().extract(LOW_WORD);
    settled(group) && forced(group) > 0 && leaving > 0 && leaving + officers < adults
}

#[cube]
fn unencumbered(group: &ActorView) -> bool {
    equal(group.investment_firm(), zero())
        && equal(group.investment_good(), zero())
        && equal(group.equity_invested(), zero())
        && equal(group.medical_officers(), zero())
        && equal(group.research_minutes(), zero())
        && equal(group.payroll_reserve(), zero())
        && equal(group.tax_treasury(), zero())
        && equal(group.charge_treasury(), zero())
        && equal(group.public_funds(), zero())
        && equal(group.transit(), zero())
}

#[cube]
fn leaves(group: &ActorView) -> bool {
    let reason = group.code::<Parting>();
    reason.is(Parting::Migrating) || reason.is(Parting::Crowded) || reason.is(Parting::Jobless)
}

#[cube]
fn optional(group: &ActorView) -> bool {
    let reason = group.code::<Parting>();
    reason.is(Parting::Poorest) || reason.is(Parting::Jobless) || reason.is(Parting::Organized)
}

#[cube]
fn forced(group: &ActorView) -> u32 {
    select(
        optional(group),
        0,
        group.parting_workers().extract(LOW_WORD),
    )
}

#[cube]
fn divides(group: &ActorView) -> bool {
    let movers = Movers::of(group, group.parting_workers().extract(LOW_WORD));
    let leaving = movers.adults(group);
    let adults = group.young_adults().extract(LOW_WORD) + group.older_adults().extract(LOW_WORD);
    optional(group) && !equal(group.parting_workers(), zero()) && leaving > 0 && leaving < adults
}

#[cube]
fn leavers(reason: Code<Parting>) -> Code<Leavers> {
    Code::<Leavers>::select(
        reason.is(Parting::Unhoused) || reason.is(Parting::Poorest),
        Code::<Leavers>::of(Leavers::Poorest),
        Code::<Leavers>::select(
            reason.is(Parting::Jobless),
            Code::<Leavers>::of(Leavers::Jobless),
            Code::<Leavers>::select(
                reason.is(Parting::Founder),
                Code::<Leavers>::of(Leavers::Wealthiest),
                Code::<Leavers>::of(Leavers::Anybody),
            ),
        ),
    )
}

#[cube]
fn jobs(roster: &Roster, group: &ActorView) -> u32 {
    group.eligible_workers().extract(LOW_WORD) - jobless(roster, group)
}

#[system(over = Actor)]
pub(crate) fn settle_households(
    group: ActorRow,
    profiles: Profiles<Reading>,
    roster: Roster,
    wallets: Wallets,
) {
    if profiles.at(Ref::beside(group.id())).kind().is_household()
        && !equal(group.living_members(), zero())
    {
        wallets.observe(&group.view(), jobs(&roster, &group.view()));
    }
}

#[system(over = Actor)]
pub(crate) fn weigh_divisions(mut group: ActorRow, profiles: Profiles<Reading>, people: People) {
    let row = group.id().row();
    let household = profiles.at(Ref::beside(group.id())).kind().is_household();
    let free = equal(group.parting_workers(), zero())
        && settled(&group.view())
        && unencumbered(&group.view());
    let crew = group.eligible_workers().extract(LOW_WORD);
    if household && free && crew > 1 {
        let idle = jobless(&people.roster, &group.view());
        let poorer = Code::<Parting>::of(Parting::Poorest);
        let members = organized(&people.roster, &group.view());
        let all_but_rich = crew - crew / comptime!(RICHEST_SHARE);
        let best = people
            .division(row, poorer, crew / 2)
            .or(&people.division(row, poorer, all_but_rich))
            .or(&people.division(row, Code::<Parting>::of(Parting::Jobless), idle))
            .or(&people.division(row, Code::<Parting>::of(Parting::Organized), members));
        group.set_parting_workers(ticks(best.workers, 0));
        group.set_code(best.reason);
    }
}

#[filter(over = Actor)]
fn transfers_people(group: ActorRow) -> bool {
    !equal(group.splits_from(), zero()) || !equal(group.joins_group(), zero())
}

#[system(over = Actor, filter = transfers_people)]
pub(crate) fn move_people(
    group: ActorRow,
    config: EconomyConfig,
    clock: Clock,
    profiles: Profiles<Reading>,
    actors: Actors,
    wallets: Wallets,
    roster: Roster,
    mut control: Control,
) {
    let own = group.id().row() + 1;
    let source = group.splits_from().extract(LOW_WORD);
    let target = group.joins_group().extract(LOW_WORD);
    let host = select(source > 0, own, target) - 1;
    let giver = select(source > 0, source, own) - 1;
    let mut host = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(host)));
    let mut giver = actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(giver)));
    let parting = giver.parting_workers().extract(LOW_WORD);
    let mut movers = Movers::of(
        &giver.view(),
        select(source > 0, parting, forced(&giver.view())),
    );
    let reason = leavers(giver.code::<Parting>());
    let staffing = jobs(&roster, &giver.view());
    wallets.observe(&giver.view(), staffing);
    wallets.observe(&host.view(), jobs(&roster, &host.view()));
    let lot = selection(&config, &clock, &profiles, giver.id().row());
    let moved = wallets.transfer(&mut giver, &mut host, movers.people, reason, lot);
    let exceeds = moved.cash > native(giver.cash())
        || moved.bread > native(giver.inventory(each_good(good_word(Good::Bread))))
        || moved.coal > native(giver.inventory(each_good(good_word(Good::Coal))))
        || moved.wood > native(giver.inventory(each_good(good_word(Good::Wood))))
        || moved.income > native(giver.income_forecast())
        || moved.arrears > native(giver.rent_arrears());
    movers.taken = moved;
    let founder = source > 0 && parts_with(&giver.view(), Parting::Founder);
    if (reason.is(Leavers::Poorest) || founder) && movers.workers < movers.crew {
        let staying = movers.crew - movers.workers;
        movers.seated = clamp(
            moved.working,
            staffing - min(staying, staffing),
            min(movers.workers, staffing),
        );
    }
    transfer_crews(&roster, &mut giver, &mut host, &movers);
    let mut faults = KernelFaults::when(
        exceeds,
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
    );
    receive_people(&mut host, &giver.view(), &movers, &mut faults);
    release_people(&mut giver, &movers, &mut faults);
    transfer_links(&roster, &mut giver, &mut host, &movers);
    if founder {
        host.set_investment_good(giver.investment_good());
        giver.set_investment_good(zero());
        giver.set_parting_workers(zero());
        host.set_eligible_workers(ticks(1, 0));
        giver.set_eligible_workers(positive(giver.eligible_workers(), ticks(1, 0)));
    }
    faults.record(&mut control.words);
}

#[cube]
fn transfer_crews(roster: &Roster, giver: &mut ActorRow, host: &mut ActorRow, movers: &Movers) {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => (),
        ComptimeOption::Some(crews) => {
            let from = Ref::<Crew>::new(giver.id().row());
            let to = Ref::<Crew>::new(host.id().row());
            let mut leaving = crews.claim(Unique::<Crew>::assume(from));
            let mut joining = crews.claim(Unique::<Crew>::assume(to));
            let everyone = giver.union_members().extract(LOW_WORD);
            let unattached = everyone - min(everyone, union_members(&leaving.view()));
            let others = host.union_members().extract(LOW_WORD);
            let before = union_members(&joining.view());
            let moving = part_of(unattached, movers.workers, movers.crew);
            if movers.workers < movers.crew && parts_with(&giver.view(), Parting::Organized) {
                share_organized(&mut leaving, &mut joining);
            } else {
                let staff = seated_workers(&leaving.view());
                let aligned = (parts_with(&giver.view(), Parting::Poorest)
                    || parts_with(&giver.view(), Parting::Founder))
                    && movers.workers < movers.crew;
                let team = select(aligned, max(staff, 1), movers.crew);
                share_crews(&mut leaving, &mut joining, movers.seated, team);
            }
            let remaining = union_members(&leaving.view()) + unattached - moving;
            let arrived = union_members(&joining.view()) - before + moving;
            giver.set_union_members(ticks(remaining, 0));
            host.set_union_members(ticks(others + arrived, 0));
        }
    }
}

#[cube]
fn transfer_links(roster: &Roster, giver: &mut ActorRow, host: &mut ActorRow, movers: &Movers) {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => (),
        ComptimeOption::Some(crews) => {
            let from = Ref::<Crew>::new(giver.id().row());
            let to = Ref::<Crew>::new(host.id().row());
            let mut leaving = crews.claim(Unique::<Crew>::assume(from));
            let mut joining = crews.claim(Unique::<Crew>::assume(to));
            report_job(giver, &leaving.view());
            report_job(host, &joining.view());
            share_homes(&mut leaving, &mut joining, movers.homes);
            report_homes(giver, &leaving.view());
            report_homes(host, &joining.view());
            share_mills(&mut leaving, &mut joining, movers.people, movers.living);
            giver.set_miller(report_mill(&leaving.view()));
            host.set_miller(report_mill(&joining.view()));
        }
    }
}

#[cube]
fn settle_in(host: &mut ActorRow, giver: &ActorView) {
    for field in COMMON_FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        let key = comptime!(cell.key).runtime();
        let value = giver.column::<Ticks>(comptime!(cell.column), key);
        host.set_column::<Ticks>(comptime!(cell.column), key, value);
    }
    host.set_move_target(zero());
    host.set_split_person(zero());
    host.set_investment_good(zero());
    host.set_estate_settled(ticks(code_word::<EstateStatus>(EstateStatus::Open), 0));
    if parts_with(giver, Parting::Unhoused) {
        host.set_landlord(zero());
        host.set_code(Code::<HousingState>::of(HousingState::Homeless));
    }
}

#[cube]
fn blend(own: u32, people: u32, others: u32, newcomers: u32) -> u32 {
    let total = u64::cast_from(own) * u64::cast_from(people)
        + u64::cast_from(others) * u64::cast_from(newcomers);
    u32::cast_from(quotient(
        total,
        u64::cast_from(people) + u64::cast_from(newcomers),
    ))
}

#[cube]
fn receive_people(
    host: &mut ActorRow,
    giver: &ActorView,
    movers: &Movers,
    faults: &mut KernelFaults,
) {
    let residents = host.living_members().extract(LOW_WORD);
    if residents == 0 {
        settle_in(host, giver);
    }
    for field in AVERAGED_FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        let key = comptime!(cell.key).runtime();
        let own = host.column::<Ticks>(comptime!(cell.column), key);
        let others = giver.column::<Ticks>(comptime!(cell.column), key);
        let blended = blend(
            own.extract(LOW_WORD),
            residents,
            others.extract(LOW_WORD),
            max(movers.people, 1),
        );
        host.set_column::<Ticks>(comptime!(cell.column), key, ticks(blended, 0));
    }
    for field in SHARED_FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        let key = comptime!(cell.key).runtime();
        let share = movers.share_of(
            field,
            giver.column::<Ticks>(comptime!(cell.column), key),
            faults,
        );
        let own = host.column::<Ticks>(comptime!(cell.column), key);
        let total = plus(own, share).accumulate(faults);
        host.set_column::<Ticks>(comptime!(cell.column), key, total);
    }
    for good in 1..comptime!(Good::COUNT as u32 + 1) {
        let at = each_good(good);
        let share = movers.goods(good, giver.inventory(at), faults);
        let total = plus(host.inventory(at), share).accumulate(faults);
        host.set_inventory(at, total);
    }
    let mut before = 0u32;
    for turn in 0..comptime!(AGE_BANDS) {
        let band = adults_first(turn);
        let movement = movers.band(giver, band, before);
        before += giver.ages(At::<Ages>::new(band)).extract(LOW_WORD);
        let people = host.ages(At::<Ages>::new(band)).extract(LOW_WORD);
        let women = host
            .female_ages(At::<FemaleAges>::new(band))
            .extract(LOW_WORD);
        let mothers = host.recovering_mothers().extract(LOW_WORD);
        host.set_ages(At::<Ages>::new(band), ticks(people + movement.people, 0));
        host.set_female_ages(
            At::<FemaleAges>::new(band),
            ticks(women + movement.women, 0),
        );
        host.set_recovering_mothers(ticks(mothers + movement.mothers, 0));
    }
    host.add_housing_available(ticks(movers.homes, 0));
    host.set_living_members(ticks(residents + movers.people, 0));
}

#[cube]
fn release_people(giver: &mut ActorRow, movers: &Movers, faults: &mut KernelFaults) {
    for field in SHARED_FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        let key = comptime!(cell.key).runtime();
        let held = giver.column::<Ticks>(comptime!(cell.column), key);
        let share = movers.share_of(field, held, faults);
        giver.set_column::<Ticks>(comptime!(cell.column), key, minus(held, share));
    }
    for good in 1..comptime!(Good::COUNT as u32 + 1) {
        let at = each_good(good);
        let held = giver.inventory(at);
        let share = movers.goods(good, held, faults);
        giver.set_inventory(at, minus(held, share));
    }
    let mut before = 0u32;
    for turn in 0..comptime!(AGE_BANDS) {
        let band = adults_first(turn);
        let movement = movers.band(&giver.view(), band, before);
        let people = giver.ages(At::<Ages>::new(band)).extract(LOW_WORD);
        let women = giver
            .female_ages(At::<FemaleAges>::new(band))
            .extract(LOW_WORD);
        let mothers = giver.recovering_mothers().extract(LOW_WORD);
        before += people;
        giver.set_ages(At::<Ages>::new(band), ticks(people - movement.people, 0));
        giver.set_female_ages(
            At::<FemaleAges>::new(band),
            ticks(women - movement.women, 0),
        );
        giver.set_recovering_mothers(ticks(mothers - movement.mothers, 0));
    }
    let staying = movers.living - movers.people;
    let homes = giver.housing_available();
    giver.set_housing_available(minus(homes, ticks(movers.homes, 0)));
    giver.set_living_members(ticks(staying, 0));
    giver.set_move_target(zero());
    if staying == 0 {
        let owner = !equal(giver.investment_firm(), zero());
        giver.set_estate_settled(ticks(
            select(
                owner,
                code_word::<EstateStatus>(EstateStatus::Open),
                code_word::<EstateStatus>(EstateStatus::Transferred),
            ),
            0,
        ));
    }
}

mod formation;
pub(crate) mod owners;
pub use formation::form_wallets;

#[cfg(test)]
mod tests;
