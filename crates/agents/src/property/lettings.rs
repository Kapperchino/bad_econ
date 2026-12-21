use super::landlords::rental_units;
use crate::*;
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{Fare, Ladder, PriceOrder, Sharing, Supply, Trade, TradeBook, TradeRows, Want},
    parameters, system,
    system::{Clock, RowId},
    table::Ref,
    tally::{Columns, Fill, Post, Sheet, Sums, Tally},
};
use bad_econ_domain::{codes::word_codes, landlords::COMMUTE_LIMIT_MINUTES};
use bad_econ_world::{
    host::{Books, Control},
    tables::{Actor, Landlord, LandlordRow, Landlords, LaterActor},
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

pub fn let_homes(world: &World, seed: u32) -> Result<()> {
    match world.rows::<Landlord>() {
        0 => Ok(()),
        _ => clear_homes(world, seed),
    }
}

fn clear_homes(world: &World, seed: u32) -> Result<()> {
    let device = &world.device;
    let config = world.config();
    let day = world.play().tune(LettingTerms { seed });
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
        fare: Fare {
            speed: config.commute_speed,
            reach: commute_reach(config.commute_speed),
        },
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
fn job_site(ledger: &Ledger<'_>, household: u32) -> u32 {
    let employer = ledger.number(Field::Employer, household);
    select(employer > 0, employer - 1, household)
}

#[cube]
fn within_reach(books: &Books, from: u32, to: u32) -> bool {
    let speed = books.config.commute_speed;
    let origin = books.profiles.at(Ref::new(from)).location();
    origin.distance(&books.profiles.at(Ref::new(to)).location())
        <= select(
            speed > u32::MAX / comptime!(COMMUTE_LIMIT_MINUTES),
            u32::MAX,
            speed * comptime!(COMMUTE_LIMIT_MINUTES),
        )
}

#[cube]
fn rent_budget(ledger: &Ledger<'_>, household: u32) -> Ticks {
    positive(
        positive(
            ledger.value(Field::Cash, household),
            ledger.value(Field::CartagePayable, household),
        ),
        ledger.value(Field::RentArrears, household),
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
}

#[cube]
impl Tenancy {
    fn kept(books: &Books, economy: &EconomyView<'_>, household: u32) -> Tenancy {
        let ledger = &economy.ledger;
        let landlord = ledger.number(Field::Landlord, household);
        let firm = select(landlord > 0, landlord - 1, household);
        let open = landlord > 0
            && equal(ledger.value(Field::RentArrears, household), zero())
            && !equal(
                ledger.good_value(GoodAccount::Inventory, good_word(Good::Housing), firm),
                zero(),
            )
            && within_reach(books, firm, job_site(ledger, household));
        let need = rental_units(economy, household);
        let kept = select(
            open,
            min(need, ledger.number(Field::HousingAvailable, household)),
            0u32,
        );
        Tenancy {
            landlord: select(kept > 0, landlord, 0u32),
            kept,
            need,
        }
    }

    fn current(ledger: &Ledger<'_>, economy: &EconomyView<'_>, household: u32) -> Tenancy {
        Tenancy {
            landlord: ledger.number(Field::Landlord, household),
            kept: ledger.number(Field::HousingAvailable, household),
            need: rental_units(economy, household),
        }
    }
}

#[system(over = Actor)]
fn keep_tenancies(id: RowId, mut books: Books, mut kept: Post<Kept>) {
    let row = id.row;
    let config = &books.config;
    let economy = EconomyView::of(&books);
    if economy.profiles.at(Ref::new(row)).kind().is_household() {
        let tenancy = Tenancy::kept(&books, &economy, row);
        let mut ledger = Ledger::new(&books.words, config);
        ledger.set_number(Field::HousingAvailable, row, tenancy.kept);
        ledger.set_number(Field::Landlord, row, tenancy.landlord);
        if tenancy.kept > 0 {
            kept.post(
                landlord_key(config, tenancy.landlord - 1),
                tenancy.kept,
                0u32,
            );
        }
    }
}

#[system(over = Actor)]
fn list_seekers(
    id: RowId,
    books: Books,
    towns: HomeTowns,
    terms: LettingTerms,
    clock: Clock,
    mut seekers: Listing<Seekers>,
) {
    let row = id.row;
    let economy = EconomyView::of(&books);
    let tenancy = Tenancy::current(&economy.ledger, &economy, row);
    if economy.profiles.at(Ref::new(row)).kind().is_household() && tenancy.need > tenancy.kept {
        let site = job_site(&economy.ledger, row);
        let place = books.profiles.at(Ref::new(site)).location();
        seekers.list(Want {
            owner: row,
            home: towns.of(place),
            node: 0u32,
            rank: turn(row, terms.seed, clock.day()),
            access: 1u32,
            limit: comptime!(HIGHEST_RENT),
            rate: 0u32,
            x: place.x,
            y: place.y,
            amount: ticks(tenancy.need, 0),
            budget: rent_budget(&economy.ledger, row),
        });
    }
}

#[system(over = Landlord)]
fn list_vacancies(
    landlord: LandlordRow,
    books: Books,
    towns: HomeTowns,
    terms: LettingTerms,
    clock: Clock,
    kept: Sums<Kept>,
    mut vacancies: Listing<Vacancies>,
) {
    let config = &books.config;
    let ledger = Ledger::new(&books.words, config);
    let firm = landlord.firm().row();
    let supply = ledger
        .good_value(GoodAccount::Inventory, good_word(Good::Housing), firm)
        .extract(LOW_WORD);
    let vacancy = supply - min(supply, kept.first(landlord_key(config, firm)));
    let operating = ledger
        .code::<EnterpriseState>(firm)
        .is(EnterpriseState::Operating);
    if vacancy > 0 && operating {
        let place = books.profiles.at(Ref::new(firm)).location();
        vacancies.list(Supply {
            owner: landlord.id().row(),
            kind: 0u32,
            home: towns.of(place),
            node: 0u32,
            rank: turn(firm, terms.seed, clock.day()),
            price: ledger.number(Field::Price, firm),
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
        let top_up = !homeless && self.own.units > 0;
        let moving = !homeless && !top_up && self.best.units >= tenancy.need;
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
        let shortfall = tenancy.need - min(tenancy.need, tenancy.kept);
        let mut settled = Settled {
            landlord: tenancy.landlord,
            housed: tenancy.kept,
            booked: 0u32,
            released: 0u32,
        };
        match choice.letting(tenancy) {
            Letting::TAKE_WORD => {
                settled.landlord = choice.best.landlord;
                settled.housed = min(choice.best.units, tenancy.need);
                settled.booked = settled.housed;
            }
            Letting::TOP_UP_WORD => {
                settled.booked = min(choice.own.units, shortfall);
                settled.housed = tenancy.kept + settled.booked;
            }
            Letting::MOVE_WORD => {
                settled.landlord = choice.best.landlord;
                settled.housed = tenancy.need;
                settled.booked = tenancy.need;
                settled.released = tenancy.kept;
            }
            _ => {}
        }
        settled
    }
}

#[system(over = Actor)]
fn book_lettings(
    id: RowId,
    mut books: Books,
    landlords: Landlords,
    trades: Listed<Trades>,
    mut booked: Post<Booked>,
    mut released: Post<Released>,
    mut census: Fill<Census>,
) {
    let row = id.row;
    let config = &books.config;
    let economy = EconomyView::of(&books);
    if economy.profiles.at(Ref::new(row)).kind().is_household() {
        let tenancy = Tenancy::current(&economy.ledger, &economy, row);
        let choice = Choice::among(&landlords, &trades.trades(), row, tenancy.landlord);
        let settled = Settled::of(&choice, &tenancy);
        let mut ledger = Ledger::new(&books.words, config);
        ledger.set_number(Field::HousingAvailable, row, settled.housed);
        ledger.set_number(Field::Landlord, row, settled.landlord);
        census.fill(HOUSED, ticks(settled.housed, 0));
        census.fill(
            UNHOUSED,
            ticks(tenancy.need - min(tenancy.need, settled.housed), 0),
        );
        if settled.booked > 0 {
            booked.post(
                landlord_key(config, settled.landlord - 1),
                settled.booked,
                0u32,
            );
        }
        if settled.released > 0 {
            released.post(
                landlord_key(config, tenancy.landlord - 1),
                settled.released,
                0u32,
            );
        }
    }
}

#[system(over = Landlord)]
fn close_lettings(
    landlord: LandlordRow,
    mut books: Books,
    mut control: Control,
    kept: Sums<Kept>,
    booked: Sums<Booked>,
    released: Sums<Released>,
    census: Columns<Census>,
) {
    let config = &books.config;
    let mut ledger = Ledger::new(&books.words, config);
    let firm = landlord.firm().row();
    let key = landlord_key(config, firm);
    let housing = good_word(Good::Housing);
    let supply = ledger.good_value(GoodAccount::Inventory, housing, firm);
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
    ledger.set(Field::Sales, firm, let_units);
    ledger.set(
        Field::Demand,
        firm,
        plus(let_units, turned_away).record(&mut control.words),
    );
    ledger.use_input(&mut control.words, housing, firm, supply, let_units);
}

pub(super) struct Rents;

impl Tally for Rents {
    type By = LaterActor;
}

#[system(over = Actor)]
pub(super) fn gather_rents(id: RowId, mut books: Books, mut rents: Post<Rents>) {
    let row = id.row;
    let config = &books.config;
    let economy = EconomyView::of(&books);
    let occupants = rental_units(&economy, row);
    let mut ledger = Ledger::new(&books.words, config);
    let landlord = ledger.number(Field::Landlord, row);
    if economy.profiles.at(Ref::new(row)).kind().is_household() {
        let housed = ledger.number(Field::HousingAvailable, row);
        ledger.set_number(Field::HousingAvailable, row, min(housed, occupants));
    }
    if landlord > 0 {
        rents.post_amount(
            landlord_key(config, landlord - 1),
            ledger.value(Field::RentPending, row),
        );
        ledger.set_number(Field::RentPending, row, 0);
    }
}
