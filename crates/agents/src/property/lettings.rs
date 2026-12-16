use super::landlords::{landlord_firm, rental_units};
use crate::*;
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    parallel::scatter::{ScatterGroups, ScatterSlots},
};
use bad_econ_core::{
    operator::{Fare, Ladder, PriceOrder, Sharing, Supply, TradeBook, TradeRows, Want},
    stream::{RecordLoad, StreamStore},
    system,
    system::{Clock, Config},
};
use bad_econ_domain::{codes::word_codes, landlords::COMMUTE_LIMIT_MINUTES};
use bad_econ_world::{
    configuration::Configuration,
    host::{Books, Control, EconomyHost},
    tables::actor,
};
use burn_wgpu::CubeTensor;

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

pub fn let_homes(host: &EconomyHost<'_>, seed: u32) -> Result<()> {
    let config = host.config();
    match config.rental_businesses {
        0 => Ok(()),
        _ => Lettings::new(host).run(host, seed),
    }
}

pub fn collect_rents(host: &EconomyHost<'_>) -> CubeTensor {
    let device = host.device();
    let config = host.config();
    let actors = config.actors as usize;
    let rents = ScatterGroups::new(device, actors, landlord_keys(config));
    host.dispatch::<_, RentInput>(
        gather_rents,
        Tiling::whole(ITEMS, actors, device.workgroup()),
        |_| RentInputLaunch {
            rents: rents.buffer.buffer_arg(),
        },
    );
    rents.sums(device)
}

fn landlord_keys(config: &Configuration) -> usize {
    (config.actors - config.first_firm).max(1) as usize
}

struct Lettings {
    actors: usize,
    landlords: usize,
    keys: usize,
}

impl Lettings {
    fn new(host: &EconomyHost<'_>) -> Self {
        let config = host.config();
        Self {
            actors: config.actors as usize,
            landlords: config.rental_businesses as usize,
            keys: landlord_keys(config),
        }
    }

    fn run(&self, host: &EconomyHost<'_>, seed: u32) -> Result<()> {
        let device = host.device();
        let config = host.config();
        let width = device.workgroup();
        let tenancies = ScatterGroups::new(device, self.actors, self.keys);
        host.dispatch::<_, TenureInput>(
            keep_tenancies,
            Tiling::whole(ITEMS, self.actors, width),
            |_| TenureInputLaunch {
                tenancies: tenancies.buffer.buffer_arg(),
            },
        );
        let committed = tenancies.sums(device);
        let seekers = StreamStore::new::<Want>(device, "seekers", self.actors, 0);
        host.dispatch::<_, SeekerInput>(
            list_seekers,
            Tiling::whole(ITEMS, self.actors, width),
            |_| SeekerInputLaunch {
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                flags: seekers.flags().buffer_arg(),
                records: seekers.records().buffer_arg(),
                seed,
            },
        );
        let vacancies = StreamStore::new::<Supply>(device, "vacancies", self.landlords, 0);
        host.dispatch::<_, VacancyInput>(
            list_vacancies,
            Tiling::whole(ITEMS, self.landlords, width),
            |_| VacancyInputLaunch {
                committed: committed.buffer_arg(),
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                flags: vacancies.flags().buffer_arg(),
                records: vacancies.records().buffer_arg(),
                seed,
            },
        );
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
        .run(device, &seekers, &[&vacancies])?;
        let book = TradeBook::by_claim(device, cleared.trades.iter(), self.actors);
        let (trades, trade_count) = match &book {
            Some(book) => (book.trades.records(), book.trades.capacity as u32),
            None => (device.empty(1), 0),
        };
        let bookings = ScatterGroups::new(device, self.actors, self.keys);
        let releases = ScatterGroups::new(device, self.actors, self.keys);
        let totals = ScatterGroups::new(device, self.actors, 1);
        host.dispatch::<_, BookingInput>(
            book_lettings,
            Tiling::whole(ITEMS, self.actors, width),
            |_| BookingInputLaunch {
                trades: trades.buffer_arg(),
                trade_count,
                bookings: bookings.buffer.buffer_arg(),
                releases: releases.buffer.buffer_arg(),
                totals: totals.buffer.buffer_arg(),
            },
        );
        let booked = bookings.sums(device);
        let released = releases.sums(device);
        let totals = totals.sums(device);
        host.dispatch::<_, CloseInput>(
            close_lettings,
            Tiling::whole(ITEMS, self.landlords, width),
            |_| CloseInputLaunch {
                committed: committed.buffer_arg(),
                booked: booked.buffer_arg(),
                released: released.buffer_arg(),
                totals: totals.buffer_arg(),
            },
        );
        Ok(())
    }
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
    books.actors.distance(from, to)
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

#[derive(CubeType, CubeLaunch)]
struct TenureInput {
    tenancies: Words,
}

#[system(threads)]
#[access(
    reads(
        Actor::employer,
        Actor::inventory,
        Actor::land_plots,
        Actor::living_members,
        Actor::rent_arrears
    ),
    writes(Actor::housing_available, Actor::landlord)
)]
fn keep_tenancies(books: Books, mut input: Config<TenureInput>, members: Members) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors {
        let economy = EconomyView::of(&books);
        let household = economy.actors.kind(row).is_household();
        let tenancy = Tenancy::kept(&books, &economy, row);
        let slots = ScatterSlots::new(config.actors);
        let mut ledger = Ledger::new(&books.words, config);
        if household {
            ledger.set_number(Field::HousingAvailable, row, tenancy.kept);
            ledger.set_number(Field::Landlord, row, tenancy.landlord);
        }
        if household && tenancy.kept > 0 {
            slots.store(
                &mut input.value.tenancies,
                row,
                landlord_key(config, tenancy.landlord - 1),
                tenancy.kept,
                0u32,
            );
        } else {
            slots.clear(&mut input.value.tenancies, row);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct SeekerInput {
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    seed: u32,
}

#[system(threads)]
#[access(reads(
    Actor::cartage_payable,
    Actor::cash,
    Actor::employer,
    Actor::housing_available,
    Actor::land_plots,
    Actor::landlord,
    Actor::living_members,
    Actor::rent_arrears
))]
fn list_seekers(books: Books, mut input: Config<SeekerInput>, clock: Clock, members: Members) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors {
        let economy = EconomyView::of(&books);
        let tenancy = Tenancy::current(&economy.ledger, &economy, row);
        let seeking = economy.actors.kind(row).is_household() && tenancy.need > tenancy.kept;
        input.value.flags.set(row, u32::cast_from(seeking));
        if seeking {
            let site = job_site(&economy.ledger, row);
            let x = books.actors.x(site);
            let y = books.actors.y(site);
            Want::store(
                &mut input.value.records,
                config.actors,
                row,
                Want {
                    owner: row,
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: turn(row, input.value.seed, clock.day()),
                    access: 1u32,
                    limit: comptime!(HIGHEST_RENT),
                    rate: 0u32,
                    x,
                    y,
                    amount: ticks(tenancy.need, 0),
                    budget: rent_budget(&economy.ledger, row),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct VacancyInput {
    committed: Words,
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    seed: u32,
}

#[system(threads)]
#[access(reads(Actor::enterprise_status, Actor::inventory, Actor::price))]
fn list_vacancies(books: Books, mut input: Config<VacancyInput>, clock: Clock, members: Members) {
    let group = members.item;
    let config = &books.config;
    if group < config.rental_businesses {
        let ledger = Ledger::new(&books.words, config);
        let firm = landlord_firm(config, group);
        let supply = ledger
            .good_value(GoodAccount::Inventory, good_word(Good::Housing), firm)
            .extract(LOW_WORD);
        let committed = input.value.committed.get(2 * landlord_key(config, firm));
        let vacancy = supply - min(supply, committed);
        let open = vacancy > 0
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating);
        input.value.flags.set(group, u32::cast_from(open));
        if open {
            let x = books.actors.x(firm);
            let y = books.actors.y(firm);
            Supply::store(
                &mut input.value.records,
                config.rental_businesses,
                group,
                Supply {
                    owner: group,
                    kind: 0u32,
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: turn(firm, input.value.seed, clock.day()),
                    price: ledger.number(Field::Price, firm),
                    x,
                    y,
                    amount: ticks(vacancy, 0),
                },
            );
        }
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
    fn among(config: &EconomyConfig, trades: &TradeRows, household: u32, incumbent: u32) -> Choice {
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
            let landlord = landlord_firm(config, trade.offer) + 1;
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

#[derive(CubeType, CubeLaunch)]
struct BookingInput {
    trades: Words,
    trade_count: u32,
    bookings: Words,
    releases: Words,
    totals: Words,
}

#[system(threads)]
#[access(
    reads(Actor::land_plots, Actor::living_members),
    writes(Actor::housing_available, Actor::landlord)
)]
fn book_lettings(books: Books, mut input: Config<BookingInput>, members: Members) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors {
        let economy = EconomyView::of(&books);
        let household = economy.actors.kind(row).is_household();
        let tenancy = Tenancy::current(&economy.ledger, &economy, row);
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let choice = Choice::among(config, &trades, row, tenancy.landlord);
        let settled = Settled::of(&choice, &tenancy);
        let slots = ScatterSlots::new(config.actors);
        let mut ledger = Ledger::new(&books.words, config);
        if household {
            ledger.set_number(Field::HousingAvailable, row, settled.housed);
            ledger.set_number(Field::Landlord, row, settled.landlord);
            slots.store(
                &mut input.value.totals,
                row,
                0u32,
                settled.housed,
                tenancy.need - min(tenancy.need, settled.housed),
            );
        } else {
            slots.clear(&mut input.value.totals, row);
        }
        if household && settled.booked > 0 {
            slots.store(
                &mut input.value.bookings,
                row,
                landlord_key(config, settled.landlord - 1),
                settled.booked,
                0u32,
            );
        } else {
            slots.clear(&mut input.value.bookings, row);
        }
        if household && settled.released > 0 {
            slots.store(
                &mut input.value.releases,
                row,
                landlord_key(config, tenancy.landlord - 1),
                settled.released,
                0u32,
            );
        } else {
            slots.clear(&mut input.value.releases, row);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct CloseInput {
    committed: Words,
    booked: Words,
    released: Words,
    totals: Words,
}

#[system(threads)]
#[access(
    reads(Actor::enterprise_status),
    writes(
        Actor::demand,
        Actor::goods_used,
        Actor::inventory,
        Actor::sales,
        Actor::used
    )
)]
fn close_lettings(books: Books, mut control: Control, input: Config<CloseInput>, members: Members) {
    let group = members.item;
    let config = &books.config;
    if group < config.rental_businesses {
        let mut ledger = Ledger::new(&books.words, config);
        let firm = landlord_firm(config, group);
        let key = 2 * landlord_key(config, firm);
        let housing = good_word(Good::Housing);
        let supply = ledger.good_value(GoodAccount::Inventory, housing, firm);
        let held = input.value.committed.get(key) + input.value.booked.get(key);
        let let_units = minimum(
            ticks(held - min(held, input.value.released.get(key)), 0),
            supply,
        );
        let full = !lt(let_units, supply) && !equal(let_units, zero());
        let turned_away = select(
            full,
            CheckedTicks::ceiling_ratio(
                ticks(input.value.totals.get(1u32), 0),
                let_units.extract(LOW_WORD),
                max(input.value.totals.get(0u32), 1),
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
}

#[derive(CubeType, CubeLaunch)]
struct RentInput {
    rents: Words,
}

#[system(threads)]
#[access(
    reads(Actor::land_plots, Actor::landlord, Actor::living_members),
    writes(Actor::housing_available, Actor::rent_pending)
)]
fn gather_rents(books: Books, mut input: Config<RentInput>, members: Members) {
    let row = members.item;
    let config = &books.config;
    if row < config.actors {
        let economy = EconomyView::of(&books);
        let occupants = rental_units(&economy, row);
        let mut ledger = Ledger::new(&books.words, config);
        let landlord = ledger.number(Field::Landlord, row);
        let household = economy.actors.kind(row).is_household();
        let tenant = household && landlord > 0;
        if household {
            let housed = ledger.number(Field::HousingAvailable, row);
            ledger.set_number(Field::HousingAvailable, row, min(housed, occupants));
        }
        let slots = ScatterSlots::new(config.actors);
        if tenant {
            slots.store(
                &mut input.value.rents,
                row,
                landlord_key(config, landlord - 1),
                ledger.number(Field::RentPending, row),
                0u32,
            );
            ledger.set_number(Field::RentPending, row, 0);
        } else {
            slots.clear(&mut input.value.rents, row);
        }
    }
}

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_compute::system::SystemSet::within(module_path!())
}
