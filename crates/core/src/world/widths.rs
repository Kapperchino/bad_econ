use super::{ownership::Dice, *};
use crate::{
    Ticks,
    fault::{ArithmeticOverflow, FaultId, Faults},
    parameters,
    prelude::Give,
    system, table,
    table::{At, ColumnId, ColumnMarker, Key, KeyCount, Ref, Table, TableName, Width},
};
use anyhow::{Result, anyhow};
use bad_econ_compute::{
    Device,
    storage::words::{minimum, ticks, zero},
    testing::device,
};
use cubecl::prelude::*;
use std::collections::BTreeSet;

const SAVERS: usize = 700;
const JARS: usize = 3;
const COINS: usize = 3;
const PART: &str = "Saver::Attic";

pub struct Jar;

impl Key for Jar {
    const COUNT: KeyCount = KeyCount::Fixed(JARS as u32);
}

#[table(narrow, part(Attic))]
pub struct Saver {
    cash: Ticks,
    #[wide]
    plain_cash: Ticks,
    #[wide]
    vault: Ticks,
    #[wide]
    plain_vault: Ticks,
    jars: Indexed<Jar, u64>,
    #[wide]
    plain_jars: Indexed<Jar, u64>,
    #[run(Coins, 3)]
    copper: Ticks,
    silver: Ticks,
    gold: Ticks,
    #[run(PlainCoins, 3)]
    #[wide]
    plain_copper: Ticks,
    #[wide]
    plain_silver: Ticks,
    #[wide]
    plain_gold: Ticks,
    #[part(Attic)]
    hoard: Indexed<Jar, Ticks>,
    #[wide]
    plain_hoard: Indexed<Jar, Ticks>,
    gifts: Ticks,
    #[wide]
    plain_gifts: Ticks,
}

#[table]
pub struct Check {
    saver: u32,
    index: u32,
    plain: u32,
    found: Ticks,
    expected: Ticks,
}

#[parameters]
pub struct Fortune {
    amount: u32,
    times: u32,
    every: u32,
    rows: u32,
}

#[cube]
fn fortune(row: u32, fortune: Fortune) -> Ticks {
    let whole = u64::cast_from(fortune.amount + row % 7) * u64::cast_from(fortune.times);
    crate::table::narrowed(whole)
}

#[system(over = Saver)]
fn earn(mut saver: SaverRow, terms: Fortune) {
    let row = saver.id().row();
    if row.is_multiple_of(terms.every) {
        let amount = fortune(row, terms);
        let jar = At::<Jar>::new(row / terms.every % comptime!(JARS as u32));
        let coin = row / terms.every % comptime!(COINS as u32);
        saver.add_cash(amount);
        saver.add_plain_cash(amount);
        saver.add_jars(jar, crate::table::native(amount));
        saver.add_plain_jars(jar, crate::table::native(amount));
        saver.add_coins(At::<Coins>::new(coin), amount);
        saver.add_plain_coins(At::<PlainCoins>::new(coin), amount);
        saver.set_hoard(jar, amount);
        saver.set_plain_hoard(jar, amount);
    }
}

#[system(over = Saver)]
fn follow_others(mut saver: SaverRow, savers: Savers, terms: Fortune) {
    let next = Ref::<Saver>::new((saver.id().row() + terms.every) % terms.rows);
    let seen = savers.at(next);
    saver.set_cash(seen.cash());
    saver.set_plain_cash(seen.plain_cash());
    for at in 0..comptime!(JARS as u32) {
        let jar = At::<Jar>::new(at);
        saver.set_jars(jar, seen.jars(jar));
        saver.set_plain_jars(jar, seen.plain_jars(jar));
        saver.set_hoard(jar, seen.hoard(jar));
        saver.set_plain_hoard(jar, seen.plain_hoard(jar));
    }
}

#[system(over = Saver)]
fn shuffle(mut saver: SaverRow, terms: Fortune) {
    let row = saver.id().row();
    if row.is_multiple_of(terms.every) {
        let amount = fortune(row, terms);
        let turned = (row / terms.every).is_multiple_of(2);
        let jar = row % comptime!(JARS as u32);
        let mut purse = saver
            .pick(saver::cash::ID, 0u32)
            .or(turned, &saver.pick(saver::vault::ID, 0u32));
        let mut plain = saver
            .pick(saver::plain_cash::ID, 0u32)
            .or(turned, &saver.pick(saver::plain_vault::ID, 0u32));
        purse.set::<Ticks>(minimum(purse.get::<Ticks>(), amount));
        plain.set::<Ticks>(minimum(plain.get::<Ticks>(), amount));
        let mut corner = saver
            .pick(saver::hoard::ID, 0u32)
            .or(turned, &saver.pick(saver::hoard::ID, jar));
        let mut opened = saver
            .pick(saver::plain_hoard::ID, 0u32)
            .or(turned, &saver.pick(saver::plain_hoard::ID, jar));
        corner.set::<Ticks>(amount);
        opened.set::<Ticks>(amount);
        saver.set_vault(amount);
        saver.set_plain_vault(amount);
    }
}

#[system(over = Saver)]
fn spend(mut saver: SaverRow, terms: Fortune) {
    if saver.id().row() % terms.every != 0 {
        saver.take_cash();
        saver.take_plain_cash();
        for at in 0..comptime!(JARS as u32) {
            let jar = At::<Jar>::new(at);
            saver.set_hoard(jar, zero());
            saver.set_plain_hoard(jar, zero());
            saver.set_coins(At::<Coins>::new(at), ticks(at, 0u32));
            saver.set_plain_coins(At::<PlainCoins>::new(at), ticks(at, 0u32));
        }
    }
}

#[system(over = Saver)]
fn share(
    saver: SaverRow,
    savers: Savers,
    mut gifts: Give<saver::gifts>,
    mut plain: Give<saver::plain_gifts>,
    terms: Fortune,
) {
    let row = saver.id().row();
    if row.is_multiple_of(terms.every) {
        let to = Ref::<Saver>::new(row * 31 % savers.count());
        gifts.give(to, fortune(row, terms));
        plain.give(to, fortune(row, terms));
    }
}

#[system(over = Check)]
fn look_up(mut check: CheckRow, savers: Savers) {
    let saver = savers.at(Ref::<Saver>::new(check.saver()));
    check.set_found(saver.by_index(check.index()));
    check.set_expected(saver.by_index(check.plain()));
}

#[system(over = Saver)]
fn stumble(saver: SaverRow, mut faults: Faults) {
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        saver.id().row() == 0,
    );
}

const TWINS: [[ColumnId; 2]; 8] = [
    [saver::cash::ID, saver::plain_cash::ID],
    [saver::vault::ID, saver::plain_vault::ID],
    [saver::jars::ID, saver::plain_jars::ID],
    [saver::copper::ID, saver::plain_copper::ID],
    [saver::silver::ID, saver::plain_silver::ID],
    [saver::gold::ID, saver::plain_gold::ID],
    [saver::hoard::ID, saver::plain_hoard::ID],
    [saver::gifts::ID, saver::plain_gifts::ID],
];

#[derive(Clone, Debug, PartialEq)]
struct Held {
    cash: u64,
    vault: u64,
    gifts: u64,
    jars: [u64; JARS],
    hoard: [u64; JARS],
    coins: [u64; COINS],
}

fn held(world: &World, version: Version) -> Result<Vec<Held>> {
    let savers = world.read_at::<Saver>(version)?;
    Ok((0..savers.cells.rows)
        .map(|row| {
            let held = Held {
                cash: savers.cash(row),
                vault: savers.vault(row),
                gifts: savers.gifts(row),
                jars: std::array::from_fn(|jar| savers.jars(row, jar)),
                hoard: std::array::from_fn(|jar| savers.hoard(row, jar)),
                coins: [savers.copper(row), savers.silver(row), savers.gold(row)],
            };
            let plain = Held {
                cash: savers.plain_cash(row),
                vault: savers.plain_vault(row),
                gifts: savers.plain_gifts(row),
                jars: std::array::from_fn(|jar| savers.plain_jars(row, jar)),
                hoard: std::array::from_fn(|jar| savers.plain_hoard(row, jar)),
                coins: [
                    savers.plain_copper(row),
                    savers.plain_silver(row),
                    savers.plain_gold(row),
                ],
            };
            assert_eq!(held, plain, "row {row}");
            held
        })
        .collect())
}

fn lookups() -> Vec<CheckHost> {
    let schema = Saver::schema();
    TWINS
        .iter()
        .flat_map(|twins| {
            let keys = schema
                .column(twins[0])
                .map_or(0, |column| match column.extents[0] {
                    KeyCount::Fixed(keys) => keys,
                    KeyCount::Named(_) => 0,
                });
            (0..keys).flat_map(|key| {
                [0, 1, 77, SAVERS - 1].map(|saver| CheckHost {
                    saver: saver as u32,
                    indexes: twins.map(|column| schema.index(column, key)),
                })
            })
        })
        .collect()
}

struct CheckHost {
    saver: u32,
    indexes: [u32; 2],
}

fn looked_up(world: &World) -> Result<()> {
    world.play().run(look_up);
    let checks = world.read::<Check>()?;
    (0..checks.cells.rows).for_each(|row| {
        assert_eq!(checks.found(row), checks.expected(row), "lookup {row}");
    });
    Ok(())
}

fn household(device: &Device) -> Result<World> {
    let checks = TableStore::filled::<Check, CheckMirror, _>(
        device,
        lookups(),
        |checks, row, CheckHost { saver, indexes }| {
            checks.set_saver(row, saver);
            checks.set_index(row, indexes[0]);
            checks.set_plain(row, indexes[1]);
        },
    );
    let mut world = World::holding(device, [checks]);
    world.keep(TableStore::cleared::<Saver>(device, SAVERS));
    (0..7).try_for_each(|_| world.save())?;
    Ok(world)
}

fn terms(world: &World, amount: u32, times: u32, every: u32) -> Fortune {
    Fortune {
        amount,
        times,
        every,
        rows: world.rows::<Saver>() as u32,
    }
}

fn width(world: &World, column: ColumnId) -> Width {
    world.home(column).layout.span(column).width
}

fn earned(world: &mut World, amount: u32, before: &[Held]) -> Result<Vec<String>> {
    world.play().tune(terms(world, amount, 1, 3)).run(earn);
    match world.check() {
        Ok(()) => Ok(Vec::new()),
        Err(error) => {
            assert_eq!(world.rewind()?, Rewound::Roomier);
            assert_eq!(held(world, Version::Live)?, before);
            let raised = error.to_string().trim_start_matches("day 0 raised ").into();
            Ok([vec![raised], earned(world, amount, before)?].concat())
        }
    }
}

#[test]
fn a_column_lies_in_one_word_until_a_value_outgrows_it_on_gpu() -> Result<()> {
    let mut world = household(&device(64)?)?;
    let own = world.table(Saver::NAME).layout.row_words();
    let wide = 2 * (3 + 2 * JARS + COINS + 1);
    assert_eq!(own, 1 + JARS + COINS + 1 + wide);
    assert_eq!(world.table(PART).layout.row_words(), JARS);
    let opening = held(&world, Version::Live)?;
    assert_eq!(earned(&mut world, 40, &opening)?, ["SeatsExhausted"]);
    let before = held(&world, Version::Live)?;
    let narrow = [saver::hoard::ID, saver::gifts::ID];
    let lying = |world: &World| {
        let columns = TWINS.iter().map(|twins| twins[0]);
        columns
            .filter(|&column| width(world, column) == Width::Narrow)
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(lying(&world).len(), TWINS.len() - 1);
    world.save()?;
    assert_eq!(
        earned(&mut world, u32::MAX - 9, &before)?,
        ["ColumnOutgrown"; 3]
    );
    assert_eq!(lying(&world), narrow.into_iter().collect());
    let after = held(&world, Version::Live)?;
    assert!(after.iter().any(|saver| saver.cash > u64::from(u32::MAX)));
    looked_up(&world)?;
    world.save()?;
    assert_eq!(held(&world, Version::Audited)?, after);
    Ok(())
}

#[test]
fn values_written_from_outside_widen_their_columns_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = household(&device)?;
    let large = |row: usize| (row as u64 + 1) << (row % 40);
    world.fill::<Saver>(|savers, row| {
        savers.set_cash(row, large(row));
        savers.set_plain_cash(row, large(row));
        savers.set_gifts(row, row as u64);
        savers.set_plain_gifts(row, row as u64);
        savers.set_hoard(row, 1, large(row));
        savers.set_plain_hoard(row, 1, large(row));
    });
    assert_eq!(width(&world, saver::cash::ID), Width::Whole);
    assert_eq!(width(&world, saver::hoard::ID), Width::Whole);
    assert_eq!(width(&world, saver::gifts::ID), Width::Narrow);
    looked_up(&world)?;
    let filled = held(&world, Version::Live)?;
    assert!((0..SAVERS).all(|row| filled[row].cash == large(row)));
    let cells = world.read_cells(saver::cash::ID, 0, 5..60)?;
    let hoard = world.read_cells(saver::hoard::ID, 1, 5..60)?;
    let gifts = world.read_cells(saver::gifts::ID, 0, 5..60)?;
    let whole = |value: &dyn Fn(usize) -> u64| {
        (5..60)
            .flat_map(|row| [value(row) as u32, (value(row) >> u32::BITS) as u32])
            .collect::<Vec<_>>()
    };
    assert_eq!([cells, hoard], [whole(&large), whole(&large)]);
    assert_eq!(gifts, whole(&|row| row as u64));
    world.save()?;
    world.play().run(stumble);
    assert!(world.check().is_err());
    assert_eq!(world.rewind()?, Rewound::Alike);
    assert_eq!(held(&world, Version::Live)?, filled);
    let mut restored = household(&device)?;
    let checkpoint = world.checkpoint()?;
    restored.restore(&checkpoint)?;
    assert_eq!(restored.digest()?, world.digest()?);
    assert_eq!(held(&restored, Version::Live)?, filled);
    Ok(())
}

#[derive(Clone, Copy)]
enum Fortunes {
    Modest,
    Vast,
}

impl Fortunes {
    fn times(self, dice: &mut Dice) -> u32 {
        match self {
            Self::Modest => 1,
            Self::Vast => [1, 1, 1, 1, 1, 1, 1, 60_000][dice.below(8)],
        }
    }

    fn bits(self, dice: &mut Dice) -> u32 {
        match self {
            Self::Modest => 16,
            Self::Vast => [16, 16, 16, 40][dice.below(4)],
        }
    }
}

struct Trial {
    world: World,
    fortunes: Fortunes,
    audited: Vec<Held>,
    replayed: usize,
    moved: usize,
}

impl Trial {
    fn work(&self, dice: &mut Dice) {
        let every = [1, 2, 7, 40][dice.below(4)];
        let times = self.fortunes.times(dice);
        let amount = dice.below(100_000) as u32;
        let terms = terms(&self.world, amount, times, every);
        let play = self.world.play().tune(terms);
        match dice.below(6) {
            0 => play.run(earn),
            1 => play.run(follow_others),
            2 => play.run(shuffle),
            3 => play.run(spend),
            4 => play.run(share),
            _ => play.run(earn).run(shuffle).run(share),
        };
    }

    fn amend(&mut self, dice: &mut Dice) -> Result<()> {
        let rows = (0..self.world.rows::<Saver>() as u32)
            .filter(|_| dice.below(11) == 0)
            .collect::<Vec<_>>();
        let bits = self.fortunes.bits(dice);
        let patches = TWINS
            .iter()
            .flat_map(|twins| {
                let excerpts = twins.map(|id| {
                    self.world
                        .excerpt(Saver::NAME, rows.clone(), |column| column == id)
                });
                let values = (0..excerpts[0].ticks())
                    .map(|_| (dice.below(3) * dice.below(1 << bits)) as u64)
                    .collect::<Vec<_>>();
                excerpts
                    .iter()
                    .flat_map(|excerpt| excerpt.written(&values))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        self.world.amend(&patches)
    }

    fn step(&mut self, dice: &mut Dice) -> Result<()> {
        match dice.below(12) {
            0..6 => {
                self.work(dice);
                Ok(())
            }
            6 => {
                let rows = self.world.rows::<Saver>() + 1 + dice.below(90);
                self.world.grow([Growth::to::<Saver>(rows)]);
                Ok(())
            }
            7..9 => self.amend(dice),
            9..11 => {
                self.world.save()?;
                self.audited = held(&self.world, Version::Live)?;
                Ok(())
            }
            _ => {
                self.work(dice);
                self.world.play().run(stumble);
                self.world.rewind()?;
                assert_eq!(held(&self.world, Version::Live)?, self.audited);
                Ok(())
            }
        }?;
        match self.world.check() {
            Ok(()) => Ok(()),
            Err(_) => {
                self.replayed += 1;
                match self.world.rewind()? {
                    Rewound::Roomier => Ok(()),
                    Rewound::Alike => Err(anyhow!("only a lack of room may fault here")),
                }
            }
        }
    }
}

fn lived(device: &Device, fortunes: Fortunes, seed: u64) -> Result<Trial> {
    let mut dice = Dice::seeded(seed);
    let world = household(device)?;
    let mut trial = Trial {
        audited: held(&world, Version::Audited)?,
        world,
        fortunes,
        replayed: 0,
        moved: 0,
    };
    (0..60).try_for_each(|step| {
        trial
            .step(&mut dice)
            .map_err(|error| error.context(format!("seed {seed} step {step}")))?;
        trial.moved += moved(&trial.world);
        held(&trial.world, Version::Live)?;
        assert_eq!(
            held(&trial.world, Version::Audited)?,
            trial.audited,
            "seed {seed} step {step}"
        );
        looked_up(&trial.world)
    })?;
    Ok(trial)
}

#[test]
fn packed_columns_match_wide_ones_through_a_random_life_on_gpu() -> Result<()> {
    let device = device(64)?;
    let replayed = (31..36)
        .map(|seed| Ok(lived(&device, Fortunes::Vast, seed)?.replayed))
        .sum::<Result<usize>>()?;
    assert!(replayed > 0);
    Ok(())
}

fn moved(world: &World) -> usize {
    let schema = &world.table(Saver::NAME).schema;
    let declared = Saver::schema();
    let columns = schema.columns.iter().zip(&declared.columns);
    columns
        .filter(|(held, declared)| held.part != declared.part)
        .count()
}

#[test]
fn rare_columns_lie_apart_through_a_random_life_on_gpu() -> Result<()> {
    let mut device = device(64)?;
    device.lodged_rows = 0;
    let trials = (51..61)
        .map(|seed| lived(&device, Fortunes::Vast, seed))
        .collect::<Result<Vec<_>>>()?;
    assert!(trials.iter().any(|trial| trial.replayed > 0));
    assert!(trials.iter().any(|trial| trial.moved > 0));
    trials.iter().try_for_each(|trial| {
        let mut restored = household(&device)?;
        restored.restore(&trial.world.checkpoint()?)?;
        assert_eq!(restored.digest()?, trial.world.digest()?);
        assert_eq!(
            held(&restored, Version::Live)?,
            held(&trial.world, Version::Live)?
        );
        Ok(())
    })
}

#[test]
fn a_rare_column_returns_to_its_table_once_most_rows_use_it_on_gpu() -> Result<()> {
    let mut device = device(64)?;
    device.lodged_rows = 0;
    let mut world = household(&device)?;
    world.play().tune(terms(&world, 9, 1, 100)).run(earn);
    world.save()?;
    assert_eq!(moved(&world), TWINS.len() - 2);
    looked_up(&world)?;
    let before = held(&world, Version::Live)?;
    let own = world.table(Saver::NAME).layout.row_words();
    let raised = earned(&mut world, 40, &before)?;
    assert!(!raised.is_empty());
    assert!(raised.iter().all(|fault| fault == "SeatsExhausted"));
    assert!(world.table(Saver::NAME).layout.row_words() > own);
    assert!(moved(&world) > 0);
    looked_up(&world)?;
    held(&world, Version::Live)?;
    Ok(())
}

fn part_of(world: &World, column: ColumnId) -> Option<&'static str> {
    world
        .table(Saver::NAME)
        .schema
        .column(column)
        .and_then(|column| column.part)
}

#[test]
fn a_column_that_fills_up_a_little_moves_between_parts_on_gpu() -> Result<()> {
    let mut device = device(64)?;
    device.lodged_rows = 0;
    let mut world = household(&device)?;
    world.fill::<Saver>(|savers, row| {
        savers.set_cash(row, row as u64 + 1);
        savers.set_plain_cash(row, row as u64 + 1);
    });
    world.save()?;
    assert_eq!(part_of(&world, saver::cash::ID), None);
    assert_eq!(part_of(&world, saver::jars::ID), Some("Saver idle"));
    world.fill::<Saver>(|savers, row| {
        let held = (row as u64 + 5) * u64::from(row % 100 == 3);
        savers.set_cash(row, 0);
        savers.set_plain_cash(row, 0);
        (0..JARS).for_each(|jar| {
            savers.set_jars(row, jar, held + held * jar as u64);
            savers.set_plain_jars(row, jar, held + held * jar as u64);
        });
    });
    let filled = held(&world, Version::Live)?;
    assert!(filled[103].jars[2] > 0);
    (0..8).try_for_each(|_| world.save())?;
    assert_eq!(part_of(&world, saver::cash::ID), Some("Saver idle"));
    assert_eq!(part_of(&world, saver::jars::ID), Some("Saver scarce"));
    assert_eq!(held(&world, Version::Live)?, filled);
    assert_eq!(held(&world, Version::Audited)?, filled);
    looked_up(&world)
}

#[test]
fn small_values_never_widen_a_column_on_gpu() -> Result<()> {
    let device = device(64)?;
    (41..46).try_for_each(|seed| {
        let world = lived(&device, Fortunes::Modest, seed)?.world;
        let narrow = TWINS.iter().map(|twins| twins[0]);
        let widened = narrow
            .filter(|&column| width(&world, column) == Width::Whole)
            .collect::<Vec<_>>();
        assert_eq!(widened, [saver::vault::ID], "seed {seed}");
        Ok(())
    })
}

#[system(over = Saver)]
fn prosper(mut saver: SaverRow) {
    let row = saver.id().row();
    let gain = ticks(row + 1, 0u32);
    saver.add_cash(saver.cash());
    saver.add_cash(gain);
    saver.add_plain_cash(saver.plain_cash());
    saver.add_plain_cash(gain);
    if row % 9 == 0 {
        let jar = At::<Jar>::new(0u32);
        saver.set_hoard(jar, saver.cash());
        saver.set_plain_hoard(jar, saver.plain_cash());
    }
}

#[test]
fn a_run_of_days_replays_until_every_value_fits_on_gpu() -> Result<()> {
    let prospering = || {
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Saver>(SAVERS, |savers, row| {
                savers.set_vault(row, row as u64);
                savers.set_plain_vault(row, row as u64);
            })
            .step(prosper);
        builder.open(3)
    };
    let mut world = prospering()?;
    world.run(20)?;
    assert_eq!(width(&world, saver::cash::ID), Width::Narrow);
    let mut resumed = prospering()?;
    world.run(20)?;
    assert_eq!(world.moment.day, 40);
    assert_eq!(width(&world, saver::cash::ID), Width::Whole);
    assert_eq!(width(&world, saver::hoard::ID), Width::Whole);
    assert_eq!(width(&world, saver::jars::ID), Width::Narrow);
    let savers = held(&world, Version::Live)?;
    (0..SAVERS).for_each(|row| {
        assert_eq!(
            savers[row].cash,
            ((1 << 40) - 1) * (row as u64 + 1),
            "{row}"
        );
    });
    resumed.restore(&world.checkpoint()?)?;
    world.run(2)?;
    resumed.run(2)?;
    assert_eq!(resumed.digest()?, world.digest()?);
    Ok(())
}
