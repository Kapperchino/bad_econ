use super::*;
use crate::{
    Ticks,
    fault::{ArithmeticOverflow, FaultId, Faults},
    parameters,
    pipeline::Pipeline,
    record,
    stream::Emit,
    system, table,
    table::{At, ColumnId, ColumnMarker, Extents, Key, KeyCount, Ref, Table, TableName},
};
use anyhow::{Result, anyhow};
use bad_econ_compute::{
    Device,
    storage::words::{equal, plus, ticks, zero},
    testing::device,
};
use cubecl::prelude::*;

const TOWN: &str = "town";
const PLACES: usize = 3;
const TURNS: usize = 4;
const WALKERS: usize = 512;
const DEPOTS: usize = 40;

pub struct Place;

impl Key for Place {
    const COUNT: KeyCount = KeyCount::Fixed(PLACES as u32);
}

pub struct Turn;

impl Key for Turn {
    const COUNT: KeyCount = KeyCount::Fixed(TURNS as u32);
}

pub struct Slot;

impl Key for Slot {
    const COUNT: KeyCount = KeyCount::Fixed((PLACES * TURNS) as u32);
}

#[table(part(Loads, standing = Depot))]
pub struct Walker {
    paid: Ticks,
    #[part(Loads)]
    load: Indexed<(Place, Turn), Ticks>,
    plain: Indexed<(Place, Turn), Ticks>,
    #[part(Loads)]
    stops: u32,
    walked: u32,
    astray: u32,
}

#[table(within = Walker)]
pub struct Depot {
    stock: Ticks,
}

#[parameters]
pub struct Route {
    gift: u32,
    every: u32,
    rows: u32,
}

struct Loads;

impl Region for Loads {
    const COLUMNS: &'static [ColumnId] = &[walker::load::ID];
}

#[system(over = Walker, per = Turn)]
fn drop_off(mut walker: WalkerRow, turn: At<Turn>, route: Route) {
    let row = walker.id().row();
    if row.is_multiple_of(route.every) {
        for at in 0..comptime!(PLACES as u32) {
            let place = At::<Place>::new(at);
            let value = ticks((route.gift + at + turn.index()) % 5, row);
            walker.set_load(place, turn, value);
            walker.set_plain(place, turn, value);
        }
    }
}

#[system(over = Walker)]
fn pass_along(mut walker: WalkerRow, walkers: Walkers, route: Route) {
    let next = (walker.id().row() + route.every) % route.rows;
    let seen = walkers.at(Ref::<Walker>::new(next));
    for at in 0..comptime!(PLACES as u32) {
        for step in 0..comptime!(TURNS as u32) {
            let place = At::<Place>::new(at);
            let turn = At::<Turn>::new(step);
            walker.set_load(place, turn, seen.load(place, turn));
            walker.set_plain(place, turn, seen.plain(place, turn));
        }
    }
}

#[system(over = Walker)]
fn unload(mut walker: WalkerRow, route: Route) {
    if walker.id().row() % route.every != 1 {
        for at in 0..comptime!(PLACES as u32) {
            for step in 0..comptime!(TURNS as u32) {
                walker.set_load(At::<Place>::new(at), At::<Turn>::new(step), zero());
                walker.set_plain(At::<Place>::new(at), At::<Turn>::new(step), zero());
            }
        }
        walker.set_stops(0u32);
        walker.set_walked(0u32);
    }
}

#[system(over = Walker)]
fn stop_over(mut walker: WalkerRow, route: Route) {
    let row = walker.id().row();
    if row % route.every == 1 {
        let key = row % comptime!((PLACES * TURNS) as u32);
        let turned = row % 2 == 0;
        let mut load = walker
            .pick(walker::load::ID, 0u32)
            .or(turned, &walker.pick(walker::load::ID, key));
        let mut plain = walker
            .pick(walker::plain::ID, 0u32)
            .or(turned, &walker.pick(walker::plain::ID, key));
        let held = plus(load.get::<Ticks>(), ticks(route.gift, row)).value;
        load.set::<Ticks>(held);
        plain.set::<Ticks>(held);
        walker.add_stops(route.gift);
        walker.add_walked(route.gift);
    }
}

#[system(over = Walker)]
fn look_about(mut walker: WalkerRow, walkers: Walkers, route: Route) {
    let mut astray = 0u32;
    for ahead in 0..3u32 {
        let next = walker.id().row() + ahead * route.every;
        let seen = walkers.at(Ref::<Walker>::new(next));
        for at in 0..comptime!(PLACES as u32) {
            for step in 0..comptime!(TURNS as u32) {
                let load = seen.load(At::<Place>::new(at), At::<Turn>::new(step));
                let plain = seen.plain(At::<Place>::new(at), At::<Turn>::new(step));
                astray += u32::cast_from(!equal(load, plain));
            }
        }
    }
    walker.set_astray(astray);
}

#[system(over = Walker, per = Slot)]
fn trace_loads(walker: WalkerRow, key: At<Slot>, mut loads: Footprint<Loads>) {
    let held = walker.pick(walker::load::ID, key.index()).get::<Ticks>();
    loads.mark::<walker::load>(walker.id().row(), key.index(), !equal(held, zero()));
}

#[system(over = Walker)]
fn stumble(mut walker: WalkerRow, mut faults: Faults) {
    let row = walker.id().row();
    walker.set_paid(ticks(row, 7));
    faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), row == 0);
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Carried {
    load: [[u64; TURNS]; PLACES],
    stops: u32,
}

fn carried(world: &World, version: Version) -> Result<Vec<Carried>> {
    let walkers = world.read_at::<Walker>(version)?;
    Ok((0..walkers.cells.rows)
        .map(|row| {
            let held = Carried {
                load: std::array::from_fn(|place| {
                    std::array::from_fn(|turn| walkers.load(row, place, turn))
                }),
                stops: walkers.stops(row),
            };
            let plain = Carried {
                load: std::array::from_fn(|place| {
                    std::array::from_fn(|turn| walkers.plain(row, place, turn))
                }),
                stops: walkers.walked(row),
            };
            assert_eq!(held, plain, "row {row}");
            held
        })
        .collect())
}

fn town(device: &Device) -> Result<World> {
    let mut world = World::holding(device, []);
    let extents = Extents::default();
    world.keep(Store::laid(
        device,
        TOWN,
        [
            Plot::of::<Walker>(&extents, WALKERS + DEPOTS),
            Plot::of::<Depot>(&extents, DEPOTS).from_row(WALKERS),
        ],
    ));
    world.save()?;
    Ok(world)
}

fn route(world: &World, gift: u32, every: u32) -> Route {
    Route {
        gift,
        every,
        rows: world.rows::<Walker>() as u32,
    }
}

fn seated(world: &World) -> Result<usize> {
    let seats = world.table("Walker::Loads seats");
    let seats = seats.download(&world.device)?;
    Ok(seats.words[..WALKERS]
        .iter()
        .filter(|&&seat| seat > 0)
        .count())
}

#[test]
fn a_part_holds_only_the_rows_that_carry_something_on_gpu() -> Result<()> {
    let world = town(&device(64)?)?;
    let part = world.table("Walker::Loads");
    let whole = world.table(Walker::NAME);
    assert_eq!(whole.layout.row_words(), 2 + 2 * PLACES * TURNS + 2);
    assert_eq!(part.layout.row_words(), 2 * PLACES * TURNS + 1);
    assert!(part.rows < WALKERS / 4 + DEPOTS);
    world.play().tune(route(&world, 0, 1)).run(unload);
    assert_eq!(seated(&world)?, 0);
    world.play().tune(route(&world, 3, 64)).run(drop_off);
    world.check()?;
    assert_eq!(seated(&world)?, WALKERS / 64);
    let held = carried(&world, Version::Live)?;
    let holding = held.iter().filter(|held| **held != Carried::default());
    assert_eq!(holding.count(), (WALKERS + DEPOTS).div_ceil(64));
    world.play().tune(route(&world, 0, 9)).run(look_about);
    let walkers = world.read::<Walker>()?;
    assert!((0..walkers.cells.rows).all(|row| walkers.astray(row) == 0));
    Ok(())
}

#[test]
fn a_crowded_part_faults_then_finds_room_after_a_rewind_on_gpu() -> Result<()> {
    let mut world = town(&device(64)?)?;
    world.play().tune(route(&world, 3, 1)).run(drop_off);
    let error = world.check().unwrap_err().to_string();
    assert!(error.contains("SeatsExhausted"), "{error}");
    assert_eq!(world.rewind()?, Rewound::Roomier);
    world.play().tune(route(&world, 3, 1)).run(drop_off);
    world.check()?;
    assert_eq!(seated(&world)?, WALKERS);
    let held = carried(&world, Version::Live)?;
    world.save()?;
    let rooms = world.table("Walker::Loads").rows;
    assert!(rooms <= 3 * WALKERS);
    world.play().tune(route(&world, 0, 200)).run(unload);
    world.compact(Walker::NAME)?;
    assert!(world.table("Walker::Loads").rows < rooms / 2);
    assert_eq!(seated(&world)?, 3);
    let left = carried(&world, Version::Live)?;
    let kept = held.iter().zip(&left).enumerate();
    assert!(kept.into_iter().all(|(row, (held, left))| match row % 200 {
        1 => held == left,
        _ => *left == Carried::default(),
    }));
    Ok(())
}

const KEEPERS: usize = 300;
const TOOLS: usize = 3;

#[table(part(Crates), part(Sheds))]
pub struct Keeper {
    cash: Ticks,
    #[part(Crates)]
    crates: Ticks,
    #[run(Tools, 3)]
    #[part(Sheds)]
    spade: Ticks,
    #[part(Sheds)]
    rake: Ticks,
    #[part(Sheds)]
    hoe: Ticks,
    debt: Ticks,
}

#[table]
pub struct Survey {
    keeper: u32,
    index: u32,
    tool: Ticks,
    found: Ticks,
}

#[cube]
fn owns_tools(row: u32) -> bool {
    row % 50 == 7
}

#[system(over = Keeper)]
fn stock_sheds(mut keeper: KeeperRow) {
    let row = keeper.id().row();
    keeper.set_cash(ticks(row, 1));
    keeper.set_debt(ticks(row, 2));
    for at in 0..comptime!(TOOLS as u32) {
        let tool = At::<Tools>::new(at);
        let held = select(owns_tools(row), ticks(row, 3 + at), zero());
        keeper.set_tools(tool, held);
        keeper.add_tools(tool, held);
    }
}

#[system(over = Survey)]
fn survey_sheds(mut survey: SurveyRow, keepers: Keepers) {
    let keeper = keepers.at(Ref::<Keeper>::new(survey.keeper()));
    survey.set_tool(keeper.tools(At::<Tools>::new(survey.index() % comptime!(TOOLS as u32))));
    survey.set_found(keeper.by_index(survey.index()));
}

fn stocked(row: usize, column: ColumnId) -> u64 {
    let word = |high: u64| row as u64 | high << u32::BITS;
    let owner = row % 50 == 7;
    let tools = [keeper::spade::ID, keeper::rake::ID, keeper::hoe::ID];
    let tool = tools.iter().position(|&tool| tool == column);
    match (row < KEEPERS, tool) {
        (false, _) => 0,
        (true, Some(at)) if owner => 2 * word(3 + at as u64),
        (true, _) if column == keeper::cash::ID => word(1),
        (true, _) if column == keeper::debt::ID => word(2),
        (true, _) => 0,
    }
}

#[test]
fn runs_and_indexed_reads_reach_the_columns_of_every_part_on_gpu() -> Result<()> {
    let device = device(64)?;
    let schema = Keeper::schema();
    let cases = schema
        .columns
        .iter()
        .flat_map(|column| {
            [0, 7, 8, 257, KEEPERS - 1, KEEPERS, 4 * KEEPERS].map(|row| (row, column.id))
        })
        .collect::<Vec<_>>();
    let surveys = TableStore::filled::<Survey, SurveyMirror, _>(
        &device,
        cases.iter(),
        |surveys, at, &(row, column)| {
            surveys.set_keeper(at, row as u32);
            surveys.set_index(at, schema.index(column, 0));
        },
    );
    let mut world = World::holding(&device, [surveys]);
    world.keep(Store::laid(
        &device,
        "keepers",
        [Plot::of::<Keeper>(&Extents::default(), KEEPERS)],
    ));
    world.play().run(stock_sheds).run(survey_sheds);
    world.check()?;
    assert_eq!(world.table("Keeper::Sheds").layout.row_words(), 2 * TOOLS);
    let surveys = world.read::<Survey>()?;
    cases.iter().enumerate().for_each(|(at, &(row, column))| {
        assert_eq!(
            surveys.found(at),
            stocked(row, column),
            "{row} {}",
            column.name
        );
    });
    let keepers = world.read::<Keeper>()?;
    (0..KEEPERS).for_each(|row| {
        assert_eq!(keepers.rake(row), stocked(row, keeper::rake::ID), "{row}");
    });
    Ok(())
}

#[system(over = Keeper)]
fn fill_crates(mut keeper: KeeperRow) {
    let row = keeper.id().row();
    keeper.set_crates(ticks(row + 1, 1));
}

#[system(over = Keeper)]
fn fill_sheds(mut keeper: KeeperRow) {
    let row = keeper.id().row();
    keeper.set_rake(ticks(row + 1, 2));
}

fn fill_both(world: &World) -> Result<()> {
    world.play().run(fill_crates);
    world.check()?;
    world.play().run(fill_sheds);
    world.check()
}

#[test]
fn a_day_that_crowds_two_parts_in_turn_keeps_the_room_of_both_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = World::holding(&device, []);
    world.keep(Store::laid(
        &device,
        "keepers",
        [Plot::of::<Keeper>(&Extents::default(), KEEPERS)],
    ));
    world.save()?;
    (0..2).try_for_each(|_| -> Result<()> {
        assert!(fill_both(&world).is_err());
        assert_eq!(world.rewind()?, Rewound::Roomier);
        Ok(())
    })?;
    fill_both(&world)?;
    world.save()?;
    let keepers = world.read::<Keeper>()?;
    (0..KEEPERS).for_each(|row| {
        let word = |high: u64| (row as u64 + 1) | high << u32::BITS;
        assert_eq!([keepers.crates(row), keepers.rake(row)], [word(1), word(2)]);
    });
    Ok(())
}

struct Dice {
    state: u64,
}

impl Dice {
    fn below(&mut self, sides: usize) -> usize {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 20) as usize % sides
    }
}

struct Trial {
    world: World,
    audited: Vec<Carried>,
    crowded: usize,
}

impl Trial {
    fn work(&self, dice: &mut Dice) {
        let every = [2, 7, 40, 150][dice.below(4)];
        let route = route(&self.world, dice.below(50) as u32, every);
        let play = self.world.play().tune(route);
        match dice.below(5) {
            0 => play.run(drop_off),
            1 => play.run(pass_along),
            2 => play.run(unload),
            3 => play.run(stop_over),
            _ => play.run(drop_off).run(pass_along).run(stop_over),
        };
    }

    fn grow(&mut self, dice: &mut Dice) {
        let most = [3, 200][dice.below(2)];
        let added = 1 + dice.below(most);
        let rows = self.world.rows::<Walker>() + added;
        self.world.grow([
            Growth::to::<Walker>(rows),
            Growth::to::<Depot>(rows - WALKERS),
        ]);
    }

    fn amend(&mut self, dice: &mut Dice) -> Result<()> {
        let rows = (0..self.world.rows::<Walker>() as u32)
            .filter(|_| dice.below(11) == 0)
            .collect::<Vec<_>>();
        let values = (0..rows.len() * PLACES * TURNS)
            .map(|_| (dice.below(3) * dice.below(1 << 40)) as u64)
            .collect::<Vec<_>>();
        let patches = [walker::load::ID, walker::plain::ID].map(|id| {
            self.world
                .excerpt(Walker::NAME, rows.clone(), |column| column == id)
                .written(&values)
                .collect::<Vec<_>>()
        });
        self.world.amend(&patches.concat())
    }

    fn save(&mut self, dice: &mut Dice) -> Result<()> {
        if dice.below(2) == 0 {
            self.world.retrace::<Loads>();
            self.world.play().run(trace_loads);
        }
        self.world.save()?;
        self.audited = carried(&self.world, Version::Live)?;
        Ok(())
    }

    fn stumble(&mut self, dice: &mut Dice) -> Result<()> {
        self.work(dice);
        self.world.play().run(stumble);
        assert!(self.world.check().is_err());
        self.world.rewind()?;
        assert_eq!(carried(&self.world, Version::Live)?, self.audited);
        Ok(())
    }

    fn step(&mut self, dice: &mut Dice) -> Result<()> {
        match dice.below(12) {
            0..5 => {
                self.work(dice);
                Ok(())
            }
            5 => {
                self.grow(dice);
                Ok(())
            }
            6..8 => self.amend(dice),
            8..10 => match self.world.check() {
                Ok(()) => self.save(dice),
                Err(_) => Ok(()),
            },
            10 => {
                self.world.clear::<Walker>();
                Ok(())
            }
            _ => self.stumble(dice),
        }?;
        match self.world.check() {
            Ok(()) => Ok(()),
            Err(_) => {
                self.crowded += 1;
                match self.world.rewind()? {
                    Rewound::Roomier => Ok(()),
                    Rewound::Alike => Err(anyhow!("only a crowded part may fault here")),
                }
            }
        }
    }
}

#[test]
fn a_part_matches_columns_stored_whole_through_a_random_life_on_gpu() -> Result<()> {
    let device = device(64)?;
    let crowded = (21..25u64)
        .map(|seed| {
            let mut dice = Dice {
                state: 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed),
            };
            let mut world = town(&device)?;
            world.follow::<Loads>();
            let mut trial = Trial {
                audited: carried(&world, Version::Audited)?,
                world,
                crowded: 0,
            };
            (0..70).try_for_each(|step| {
                trial
                    .step(&mut dice)
                    .map_err(|error| error.context(format!("seed {seed} step {step}")))?;
                carried(&trial.world, Version::Live)?;
                assert_eq!(
                    carried(&trial.world, Version::Audited)?,
                    trial.audited,
                    "seed {seed} step {step}"
                );
                trial
                    .world
                    .play()
                    .tune(route(&trial.world, 0, 5))
                    .run(look_about);
                let walkers = trial.world.read::<Walker>()?;
                assert!((0..walkers.cells.rows).all(|row| walkers.astray(row) == 0));
                Ok::<_, anyhow::Error>(())
            })?;
            Ok(trial.crowded)
        })
        .sum::<Result<usize>>()?;
    assert!(crowded > 0);
    Ok(())
}

#[table(part(Packs))]
pub struct Porter {
    #[identity]
    number: Ticks,
    #[opening]
    age: u32,
    #[part(Packs)]
    pack: Indexed<Turn, Ticks>,
    plain: Indexed<Turn, Ticks>,
}

#[record]
pub struct Apprentice {
    master: Ref<Porter>,
}

#[system(over = Porter)]
fn pack_up(mut porter: PorterRow) {
    let age = porter.age();
    if age % 5 == 0 {
        let turn = At::<Turn>::new(age / 5 % comptime!(TURNS as u32));
        let value = ticks(age, porter.id().row());
        porter.set_pack(turn, value);
        porter.set_plain(turn, value);
    }
    if age % 9 == 0 {
        for step in 0..comptime!(TURNS as u32) {
            porter.set_pack(At::<Turn>::new(step), zero());
            porter.set_plain(At::<Turn>::new(step), zero());
        }
    }
    porter.set_age(age + 1);
}

#[system(over = Porter)]
fn hire(porter: PorterRow, mut hired: Emit<Apprentice>) {
    if porter.age() % 20 == 3 {
        hired.emit(Apprentice {
            master: porter.id(),
        });
    }
}

#[system(over = Porter)]
fn retire(porter: PorterRow, mut gone: Emit<Despawn<Porter>>) {
    if porter.age() >= 60 {
        gone.emit(Despawn::<Porter>::new(porter.id()));
    }
}

#[system(over = Stream<Apprentice>)]
fn equip(apprentice: Apprentice, mut porter: PorterRow) {
    let value = ticks(apprentice.master.row(), 1);
    porter.set_pack(At::<Turn>::new(1u32), value);
    porter.set_plain(At::<Turn>::new(1u32), value);
}

const PORTERS: usize = 300;

fn porters() -> WorldBuilder {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Porter>(PORTERS, |porters, row| {
            porters.set_age(row, (row * 7 % 60) as u32);
        })
        .step(pack_up);
    builder
}

fn packed(world: &World) -> Result<usize> {
    let porters = world.read::<Porter>()?;
    let rows = 0..porters.cells.rows;
    Ok(rows
        .filter(|&row| {
            let pack: [u64; TURNS] = std::array::from_fn(|turn| porters.pack(row, turn));
            let plain: [u64; TURNS] = std::array::from_fn(|turn| porters.plain(row, turn));
            assert_eq!(pack, plain, "row {row}");
            pack != [0; TURNS]
        })
        .count())
}

#[test]
fn a_part_follows_births_deaths_and_checkpoints_on_gpu() -> Result<()> {
    let moving = || {
        let mut builder = porters();
        builder.despawn::<Porter>(Pipeline::from(retire));
        builder.spawn::<Porter, Apprentice, _>(Pipeline::from(hire), equip);
        builder.open(3)
    };
    let mut world = moving()?;
    (0..20).try_for_each(|_| {
        world.advance()?;
        assert!(packed(&world)? > 0);
        Ok::<_, anyhow::Error>(())
    })?;
    let checkpoint = world.checkpoint()?;
    let porter = &checkpoint.tables["Porter"];
    assert!(porter.columns.iter().any(|(name, _)| name == "pack"));
    assert_eq!(checkpoint.tables.len(), 1);
    let mut resumed = moving()?;
    resumed.restore(&checkpoint)?;
    assert_eq!(resumed.digest()?, world.digest()?);
    (0..5).try_for_each(|_| {
        world.advance()?;
        resumed.advance().map(|_| ())
    })?;
    assert_eq!(resumed.digest()?, world.digest()?);
    Ok(())
}

#[test]
fn a_run_of_days_replays_until_every_row_has_a_seat_on_gpu() -> Result<()> {
    let mut world = porters().open(3)?;
    let opening = world.table("Porter::Packs").rows;
    world.run(40)?;
    assert_eq!(world.moment.day, 40);
    assert!(packed(&world)? > opening);
    let mut stepped = porters().open(3)?;
    (0..40).try_for_each(|_| stepped.advance().map(|_| ()))?;
    assert_eq!(stepped.digest()?, world.digest()?);
    Ok(())
}
