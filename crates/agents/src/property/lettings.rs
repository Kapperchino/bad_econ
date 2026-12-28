use super::{landlords::rental_units, rent::current_quote};
use crate::*;
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{Fare, Ladder, PriceOrder, Sharing, Supply, Trade, TradeBook, TradeRows, Want},
    parameters, system,
    system::Clock,
    table::{At, Ref, Unique},
    tally::{Columns, Fill, Post, Sheet, Sums, Tally},
};
use bad_econ_domain::{codes::word_codes, landlords::COMMUTE_LIMIT_MINUTES};
use bad_econ_world::{
    business::operating,
    crews::Roster,
    host::Control,
    lodgings::{self, LODGES, homes_held, report_homes, trim_homes},
    purses::Means,
    service::unfunded_freight,
    stock::{each_good, use_input},
    tables::{
        Actor, ActorRow, ActorView, Actors, Crew, CrewRow, Landlord, LandlordRow, Landlords,
        LaterActor, Lodge,
    },
    towns::HomeTowns,
    world::World,
};

const TURN_BITS: u32 = 16;
const HIGHEST_RENT: u32 = u32::MAX / 2;

word_codes! {
    #[derive(Clone, Copy)]
    enum Letting {
        Stay = 0,
        Take = 1 => TAKE_WORD,
        TopUp = 2 => TOP_UP_WORD,
        Move = 3 => MOVE_WORD,
    }
}

struct Seekers;
struct Vacancies;
struct Trades;

impl List for Seekers {
    type Row = Want;
}

impl List for Vacancies {
    type Row = Supply;
}

impl List for Trades {
    type Row = Trade;
}

struct Kept;
struct Booked;
struct Released;

impl Tally for Kept {
    type By = LaterActor;
}

impl Tally for Booked {
    type By = LaterActor;
}

impl Tally for Released {
    type By = LaterActor;
}

struct Census;

impl Sheet for Census {
    const COLUMNS: usize = 2;
}

const HOUSED: u32 = 0;
const UNHOUSED: u32 = 1;

#[parameters]
struct LettingTerms {
    seed: u32,
}

pub fn let_homes(world: &World) -> Result<()> {
    let device = &world.device;
    let config = world.config();
    let day = world.play().tune(LettingTerms {
        seed: world.scenario.config().seed as u32,
    });
    day.run(keep_tenancies)
        .run(list_seekers)
        .run(list_vacancies);
    let seekers = day.list::<Seekers>();
    let cleared = Ladder {
        levels: &config.towns.nationwide(),
        want_bits: TURN_BITS,
        supply_bits: TURN_BITS,
        wants: Sharing::InTurn,
        supplies: Sharing::InTurn,
        prices: PriceOrder::CheapestFirst,
        fare: Fare::new(config.commute_speed, commute_reach(config.commute_speed)),
    }
    .run(device, &seekers, &[&day.list::<Vacancies>()])?;
    day.hand_over::<Trades>(TradeBook::listed(device, &cleared.trades, seekers.capacity))
        .run(book_lettings)
        .run(close_lettings);
    Ok(())
}

fn commute_reach(speed: u32) -> u32 {
    speed.saturating_mul(COMMUTE_LIMIT_MINUTES)
}

#[cube]
fn turn(actor: u32, seed: u32, day: u32) -> u32 {
    mix(actor ^ mix(seed ^ day)) >> comptime!(u32::BITS - TURN_BITS)
}

#[cube]
fn job_site(household: &ActorView) -> u32 {
    let employer = household.employer().extract(LOW_WORD);
    select(employer > 0, employer - 1, household.id().row())
}

#[cube]
fn within_reach(config: &EconomyConfig, profiles: &Profiles<Reading>, from: u32, to: u32) -> bool {
    let speed = config.commute_speed;
    let origin = profiles.at(Ref::new(from)).location();
    origin.distance(&profiles.at(Ref::new(to)).location())
        <= select(
            speed > u32::MAX / comptime!(COMMUTE_LIMIT_MINUTES),
            u32::MAX,
            speed * comptime!(COMMUTE_LIMIT_MINUTES),
        )
}

#[cube]
fn rent_budget(config: &EconomyConfig, household: &ActorView) -> Ticks {
    positive(
        positive(household.cash(), unfunded_freight(config, household)),
        household.rent_arrears(),
    )
}

#[cube]
fn landlord_key(config: &EconomyConfig, landlord: u32) -> u32 {
    landlord - config.first_firm
}

#[derive(CubeType)]
struct Tenancy {
    landlord: u32,
    kept: u32,
    need: u32,
    sought: u32,
}

#[cube]
impl Tenancy {
    fn kept(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        household: &ActorView,
    ) -> Tenancy {
        let landlord = household.landlord().extract(LOW_WORD);
        let firm = select(landlord > 0, landlord - 1, household.id().row());
        let open = landlord > 0
            && !equal(
                actors
                    .at(Ref::<Actor>::new(firm))
                    .inventory(each_good(good_word(Good::Housing))),
                zero(),
            )
            && within_reach(config, profiles, firm, job_site(household));
        let need = rental_units(config, profiles, household);
        let kept = select(
            open,
            min(need, household.housing_available().extract(LOW_WORD)),
            0u32,
        );
        Tenancy {
            landlord: select(kept > 0, landlord, 0u32),
            kept,
            need,
            sought: need,
        }
    }

    fn current(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        means: &Means,
        household: &ActorView,
        lot: u32,
    ) -> Tenancy {
        let kept = household.housing_available().extract(LOW_WORD);
        let need = rental_units(config, profiles, household);
        let homeless = need - min(need, kept);
        let debtors = select(means.shared(), homeless, need);
        let owed = quotient_up(
            native(household.rent_arrears()),
            u64::cast_from(max(debtors, 1)),
        );
        let least = u64::cast_from(current_quote(config, actors, household)) + owed;
        let able = means.glance(household, lot).people_with(least);
        Tenancy {
            landlord: household.landlord().extract(LOW_WORD),
            kept,
            need,
            sought: max(kept, min(able, need)),
        }
    }
}

#[system(over = Actor)]
fn keep_tenancies(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    roster: Roster,
    mut kept: Post<Kept>,
) {
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        #[comptime]
        match &roster.crews {
            ComptimeOption::None => {
                let tenancy = Tenancy::kept(&config, &profiles, &actors, &row.view());
                row.set_housing_available(ticks(tenancy.kept, 0));
                row.set_landlord(ticks(tenancy.landlord, 0));
                if tenancy.kept > 0 {
                    kept.post(
                        landlord_key(&config, tenancy.landlord - 1),
                        tenancy.kept,
                        0u32,
                    );
                }
            }
            ComptimeOption::Some(crews) => {
                let mut crew =
                    crews.claim(Unique::<Crew>::assume(Ref::<Crew>::new(row.id().row())));
                keep_homes(&config, &profiles, &actors, &row.view(), &mut crew);
                for seat in 0..comptime!(LODGES) {
                    let home = lodgings::Tenancy::at(&crew.view(), seat);
                    if home.homes > 0 {
                        kept.post(landlord_key(&config, home.landlord - 1), home.homes, 0u32);
                    }
                }
                report_homes(&mut row, &crew.view());
            }
        }
    }
}

#[cube]
fn lets(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    household: &ActorView,
    landlord: u32,
) -> bool {
    let housing = each_good(good_word(Good::Housing));
    !equal(
        actors.at(Ref::<Actor>::new(landlord)).inventory(housing),
        zero(),
    ) && within_reach(config, profiles, landlord, job_site(household))
}

#[cube]
fn keep_homes(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    actors: &Actors,
    household: &ActorView,
    crew: &mut CrewRow,
) {
    for seat in 0..comptime!(LODGES) {
        let home = lodgings::Tenancy::at(&crew.view(), seat);
        if home.homes > 0 && !lets(config, profiles, actors, household, home.landlord - 1) {
            lodgings::Tenancy {
                landlord: 0u32,
                homes: 0u32,
            }
            .settle(crew, seat);
        }
    }
    let held = homes_held(&crew.view());
    trim_homes(crew, min(held, rental_units(config, profiles, household)));
}

#[system(over = Actor)]
fn list_seekers(
    row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    means: Means,
    towns: HomeTowns,
    terms: LettingTerms,
    clock: Clock,
    roster: Roster,
    mut seekers: Listing<Seekers>,
) {
    let household = row.view();
    let tenancy = Tenancy::current(
        &config,
        &profiles,
        &actors,
        &means,
        &household,
        mix(terms.seed ^ clock.day()),
    );
    if profiles.at(Ref::beside(row.id())).kind().is_household() && tenancy.sought > tenancy.kept {
        let site = job_site(&household);
        let place = profiles.at(Ref::new(site)).location();
        seekers.list(Want {
            owner: row.id().row(),
            home: towns.of(place),
            node: 0u32,
            rank: turn(row.id().row(), terms.seed, clock.day()),
            access: 1u32,
            limit: comptime!(HIGHEST_RENT),
            rate: 0u32,
            x: place.x,
            y: place.y,
            amount: ticks(tenancy.sought - standing_homes(&roster, &tenancy), 0),
            budget: rent_budget(&config, &household),
        });
    }
}

#[cube]
fn standing_homes(roster: &Roster, tenancy: &Tenancy) -> u32 {
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => 0u32.runtime(),
        ComptimeOption::Some(_) => tenancy.kept,
    }
}

#[system(over = Landlord)]
fn list_vacancies(
    landlord: LandlordRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    towns: HomeTowns,
    terms: LettingTerms,
    clock: Clock,
    kept: Sums<Kept>,
    mut vacancies: Listing<Vacancies>,
) {
    let firm = actors.at(landlord.firm().target());
    let supply = firm
        .inventory(each_good(good_word(Good::Housing)))
        .extract(LOW_WORD);
    let vacancy = supply - min(supply, kept.first(landlord_key(&config, firm.id().row())));
    let operating = operating(&firm);
    if vacancy > 0 && operating {
        let place = profiles.at(Ref::beside(firm.id())).location();
        vacancies.list(Supply {
            owner: landlord.id().row(),
            kind: 0u32,
            home: towns.of(place),
            node: 0u32,
            rank: turn(firm.id().row(), terms.seed, clock.day()),
            price: firm.price().extract(LOW_WORD),
            x: place.x,
            y: place.y,
            amount: ticks(vacancy, 0),
        });
    }
}

#[derive(CubeType)]
struct Offer {
    landlord: u32,
    units: u32,
}

#[derive(CubeType)]
struct Choice {
    own: Offer,
    best: Offer,
}

#[cube]
impl Choice {
    fn among(landlords: &Landlords, trades: &TradeRows, household: u32, incumbent: u32) -> Choice {
        let first = trades.first(household);
        let last = trades.first(household + 1);
        let mut choice = Choice {
            own: Offer {
                landlord: 0u32,
                units: 0u32,
            },
            best: Offer {
                landlord: 0u32,
                units: 0u32,
            },
        };
        for row in first..last {
            let trade = trades.trade(row);
            let offering = landlords.at(Ref::<Landlord>::new(trade.offer));
            let landlord = offering.firm().row() + 1;
            let units = trade.amount.extract(LOW_WORD);
            let own = landlord == incumbent;
            let better = !own && units > choice.best.units;
            choice.own.landlord = select(own, landlord, choice.own.landlord);
            choice.own.units = select(own, units, choice.own.units);
            choice.best.landlord = select(better, landlord, choice.best.landlord);
            choice.best.units = select(better, units, choice.best.units);
        }
        choice
    }

    fn letting(&self, tenancy: &Tenancy) -> u32 {
        let homeless = tenancy.landlord == 0;
        let take = homeless && self.best.units > 0;
        let moving = !homeless && self.best.units > tenancy.kept + self.own.units;
        let top_up = !homeless && !moving && self.own.units > 0;
        select(
            take,
            code_word::<Letting>(Letting::Take),
            select(
                top_up,
                code_word::<Letting>(Letting::TopUp),
                select(
                    moving,
                    code_word::<Letting>(Letting::Move),
                    code_word::<Letting>(Letting::Stay),
                ),
            ),
        )
    }
}

#[derive(CubeType)]
struct Settled {
    landlord: u32,
    housed: u32,
    booked: u32,
    released: u32,
}

#[cube]
impl Settled {
    fn of(choice: &Choice, tenancy: &Tenancy) -> Settled {
        let shortfall = tenancy.sought - min(tenancy.sought, tenancy.kept);
        let mut settled = Settled {
            landlord: tenancy.landlord,
            housed: tenancy.kept,
            booked: 0u32,
            released: 0u32,
        };
        match choice.letting(tenancy) {
            Letting::TAKE_WORD => {
                settled.landlord = choice.best.landlord;
                settled.housed = min(choice.best.units, tenancy.sought);
                settled.booked = settled.housed;
            }
            Letting::TOP_UP_WORD => {
                settled.booked = min(choice.own.units, shortfall);
                settled.housed = tenancy.kept + settled.booked;
            }
            Letting::MOVE_WORD => {
                settled.landlord = choice.best.landlord;
                settled.housed = min(choice.best.units, tenancy.sought);
                settled.booked = settled.housed;
                settled.released = tenancy.kept;
            }
            _ => {}
        }
        settled
    }
}

#[system(over = Actor)]
fn book_lettings(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    means: Means,
    terms: LettingTerms,
    clock: Clock,
    landlords: Landlords,
    trades: Listed<Trades>,
    roster: Roster,
    mut booked: Post<Booked>,
    mut released: Post<Released>,
    mut census: Fill<Census>,
) {
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let tenancy = Tenancy::current(
            &config,
            &profiles,
            &actors,
            &means,
            &row.view(),
            mix(terms.seed ^ clock.day()),
        );
        #[comptime]
        match &roster.crews {
            ComptimeOption::None => {
                let choice = Choice::among(
                    &landlords,
                    &trades.trades(),
                    row.id().row(),
                    tenancy.landlord,
                );
                let settled = Settled::of(&choice, &tenancy);
                row.set_housing_available(ticks(settled.housed, 0));
                row.set_landlord(ticks(settled.landlord, 0));
                if settled.booked > 0 {
                    booked.post(
                        landlord_key(&config, settled.landlord - 1),
                        settled.booked,
                        0u32,
                    );
                }
                if settled.released > 0 {
                    released.post(
                        landlord_key(&config, tenancy.landlord - 1),
                        settled.released,
                        0u32,
                    );
                }
            }
            ComptimeOption::Some(crews) => {
                let own = row.id().row();
                let mut crew = crews.claim(Unique::<Crew>::assume(Ref::<Crew>::new(own)));
                let trades = trades.trades();
                let mut left = tenancy.sought - min(tenancy.sought, tenancy.kept);
                for at in trades.first(own)..trades.first(own + 1) {
                    let trade = trades.trade(at);
                    let landlord = landlords.at(Ref::<Landlord>::new(trade.offer)).firm().row();
                    let taken = lodgings::Tenancy {
                        landlord: landlord + 1,
                        homes: min(left, trade.amount.extract(LOW_WORD)),
                    }
                    .join(&mut crew);
                    if taken > 0 {
                        booked.post(landlord_key(&config, landlord), taken, 0u32);
                    }
                    left -= taken;
                }
                report_homes(&mut row, &crew.view());
            }
        }
        let housed = row.housing_available().extract(LOW_WORD);
        census.fill(HOUSED, ticks(housed, 0));
        census.fill(UNHOUSED, ticks(tenancy.need - min(tenancy.need, housed), 0));
    }
}

#[system(over = Landlord)]
fn close_lettings(
    landlord: LandlordRow,
    config: EconomyConfig,
    actors: Actors,
    mut control: Control,
    kept: Sums<Kept>,
    booked: Sums<Booked>,
    released: Sums<Released>,
    census: Columns<Census>,
) {
    let mut firm = actors.claim(landlord.firm());
    let key = landlord_key(&config, firm.id().row());
    let housing = good_word(Good::Housing);
    let supply = firm.inventory(each_good(housing));
    let held = kept.first(key) + booked.first(key);
    let let_units = minimum(ticks(held - min(held, released.first(key)), 0), supply);
    let full = !lt(let_units, supply) && !equal(let_units, zero());
    let turned_away = select(
        full,
        CheckedTicks::ceiling_ratio(
            census.total(UNHOUSED),
            let_units.extract(LOW_WORD),
            max(census.total(HOUSED).extract(LOW_WORD), 1),
        )
        .value,
        zero(),
    );
    firm.set_sales(let_units);
    firm.set_demand(plus(let_units, turned_away).record(&mut control.words));
    use_input(&mut firm, housing, supply, let_units);
}

pub(super) struct Rents;

impl Tally for Rents {
    type By = LaterActor;
}

#[system(over = Actor)]
pub(super) fn gather_rents(
    mut row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    roster: Roster,
    mut rents: Post<Rents>,
) {
    let occupants = rental_units(&config, &profiles, &row.view());
    let landlord = row.landlord().extract(LOW_WORD);
    if profiles.at(Ref::beside(row.id())).kind().is_household() {
        let housed = row.housing_available().extract(LOW_WORD);
        row.set_housing_available(ticks(min(housed, occupants), 0));
    }
    #[comptime]
    match &roster.crews {
        ComptimeOption::None => (),
        ComptimeOption::Some(crews) => {
            let mut crew = crews.claim(Unique::<Crew>::assume(Ref::<Crew>::new(row.id().row())));
            let mut pending = row.rent_pending();
            for seat in 0..comptime!(LODGES) {
                let home = lodgings::Tenancy::at(&crew.view(), seat);
                let at = At::<Lodge>::new(seat);
                let due = crew.rent(at);
                if !equal(due, zero()) {
                    rents.post_amount(landlord_key(&config, home.landlord - 1), due);
                    pending = minus(pending, due);
                    crew.set_rent(at, zero());
                }
            }
            row.set_rent_pending(pending);
            if profiles.at(Ref::beside(row.id())).kind().is_household() {
                trim_homes(&mut crew, row.housing_available().extract(LOW_WORD));
            }
        }
    }
    if landlord > 0 {
        rents.post_amount(landlord_key(&config, landlord - 1), row.rent_pending());
        row.set_rent_pending(zero());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use bad_econ_compute::testing::device;
    use bad_econ_core::world::Version;
    use bad_econ_domain::{
        ActorKind, Detail, Economy, Experiment, Field, GroupTarget, HousingState, PURSE_WORDS,
        Scenario,
    };
    use bad_econ_world::{configuration::Configured, world::Opening};

    #[test]
    fn a_group_finds_homes_for_exactly_those_who_can_pay_on_gpu() -> Result<()> {
        struct Tenants {
            broke: u32,
            housed: u64,
            next_housed: u64,
        }
        const PEOPLE: u32 = 10;
        const EACH: u32 = 500;
        let groups = [
            Tenants {
                broke: 6,
                housed: 3,
                next_housed: 4,
            },
            Tenants {
                broke: 0,
                housed: 3,
                next_housed: 10,
            },
            Tenants {
                broke: 8,
                housed: 3,
                next_housed: 3,
            },
            Tenants {
                broke: 4,
                housed: 0,
                next_housed: 6,
            },
            Tenants {
                broke: 10,
                housed: 0,
                next_housed: 0,
            },
        ];
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        let landlords = (0..state.actors.len())
            .filter(|&row| state.actors.kind(row) == ActorKind::Firm(Good::Housing))
            .collect::<Vec<_>>();
        landlords
            .iter()
            .for_each(|&row| state.set(Field::Housing, row, 5_000));
        let landlord = *landlords.first().context("a town has a landlord")? as u64 + 1;
        groups.iter().enumerate().for_each(|(row, group)| {
            let able = PEOPLE - group.broke;
            let height = (f64::from(EACH).sqrt() * 65_536.0) as u32;
            let wallet = [group.broke, able, able * EACH, 0, height];
            state.purses[row * PURSE_WORDS..][..PURSE_WORDS]
                .iter_mut()
                .zip(wallet.into_iter().chain(std::iter::repeat(0)))
                .for_each(|(word, value)| *word = value);
            let settled = group.housed > 0;
            let housing = [HousingState::Homeless, HousingState::Housed][usize::from(settled)];
            [
                (Field::LandPlots, 0),
                (Field::LivingMembers, u64::from(PEOPLE)),
                (Field::RentArrears, 0),
                (Field::Cash, u64::from(able * EACH)),
                (Field::Landlord, landlord * u64::from(settled)),
                (Field::HousingAvailable, group.housed),
                (Field::HousingStatus, housing as u64),
            ]
            .into_iter()
            .for_each(|(field, value)| state.set(field, row, value));
        });
        let device = device(64)?;
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        };
        let world = World::new(&device, opening)?;
        let_homes(&world)?;
        state.values = world.ledger(Version::Live)?;
        groups.iter().enumerate().for_each(|(row, group)| {
            assert_eq!(
                state.get(Field::HousingAvailable, row),
                group.next_housed,
                "group {row}"
            );
        });
        Ok(())
    }
}
