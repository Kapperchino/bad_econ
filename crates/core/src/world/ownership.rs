use super::*;
use crate::{
    Ticks,
    fault::{ArithmeticOverflow, FaultId, Faults},
    index::Partition,
    operator::Excerpt,
    parameters,
    play::Play,
    policy::{Daily, Reset},
    schedule::{CompiledSchedule, ConflictRule, Driver, HostStage, Schedule},
    system,
    system::{Clock, Config, Constant, FrameArg, Res, ResMut, Resource, RowId},
    table,
    table::{At, ColumnId, ColumnMarker, Extents, Key, KeyCount, Ref, Table, TableName},
    tally::{Fill, Sheet},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    capabilities::{PlaneOps, Platform},
    gpu::{profiling::Metering, tensor::same_buffer},
    storage::{
        layout::decode,
        tiles::Words,
        words::{equal, plus, ticks, zero},
    },
    system::AsBufferArg,
    testing::device,
};
use cubecl::prelude::*;

const BANK: &str = "bank";
const SLOTS: usize = 12;
const SAVERS: usize = 500;
const OFFICES: usize = 7;

pub struct Slot;

impl Key for Slot {
    const COUNT: KeyCount = KeyCount::Fixed(SLOTS as u32);
}

#[table]
pub struct Saver {
    #[identity]
    number: Ticks,
    purse: Ticks,
    visits: u32,
    office: Ref<Office>,
    tray: Indexed<Slot, Ticks>,
}

#[table]
pub struct Office {
    cash: Ticks,
    staff: u32,
}

#[table]
pub struct Letter {
    saver: Ref<Saver>,
    #[policy(Reset<Daily>)]
    read: u32,
}

#[table]
pub struct Clerk {
    office: Ref<Office>,
}

#[parameters]
pub struct Terms {
    gift: u32,
    every: u32,
}

struct Trays;

impl Region for Trays {
    const COLUMNS: &'static [ColumnId] = &[saver::tray::ID];
}

#[system(over = Saver)]
fn visit_office(mut saver: SaverRow, terms: Terms) {
    let row = saver.id().row();
    if row.is_multiple_of(terms.every) {
        saver.add_purse(ticks(terms.gift + row, 0));
        saver.add_visits(1u32);
    }
}

#[system(over = Saver)]
fn fill_tray(mut saver: SaverRow, terms: Terms) {
    let row = saver.id().row();
    let slot = At::<Slot>::new((row + terms.gift) % comptime!(SLOTS as u32));
    let filled = row.is_multiple_of(terms.every);
    saver.set_tray(slot, select(filled, ticks(terms.gift, row), zero()));
}

#[system(over = Office)]
fn count_deposits(mut office: OfficeRow, savers: Savers, held: Partition<saver::office>) {
    let row = office.id().row();
    let count = held.count(row);
    let mut cash = office.cash();
    for at in 0..count {
        cash = plus(cash, savers.at(held.nth(row, at)).purse()).value;
    }
    office.set_cash(cash);
    office.set_staff(count);
}

#[system(over = Office)]
fn break_bank(mut office: OfficeRow, mut faults: Faults) {
    let row = office.id().row();
    office.set_cash(ticks(row, 7));
    faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), row == 0);
}

#[system(over = Saver, per = Slot)]
fn trace_trays(saver: SaverRow, slot: At<Slot>, mut trays: Footprint<Trays>) {
    let row = saver.id().row();
    let key = slot.index();
    let held = saver.tray(slot);
    trays.mark::<saver::tray>(row, key, !equal(held, zero()));
}

#[derive(Clone, Debug, Default, PartialEq)]
struct SaverCells {
    number: u64,
    purse: u64,
    visits: u32,
    office: u32,
    tray: [u64; SLOTS],
}

#[derive(Clone, Debug, Default, PartialEq)]
struct OfficeCells {
    cash: u64,
    staff: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Books {
    savers: Vec<SaverCells>,
    offices: Vec<OfficeCells>,
    letters: Vec<u32>,
}

fn columns(schemas: impl IntoIterator<Item = crate::table::TableSchema>) -> Vec<ColumnId> {
    schemas
        .into_iter()
        .flat_map(|schema| schema.columns)
        .map(|column| column.id)
        .collect()
}

impl Books {
    fn opening() -> Self {
        Self {
            savers: (0..SAVERS)
                .map(|row| SaverCells {
                    number: row as u64 + 1,
                    purse: (row as u64) << (row % 30),
                    office: (row * 5 % OFFICES) as u32,
                    ..SaverCells::default()
                })
                .collect(),
            offices: vec![OfficeCells::default(); OFFICES],
            letters: Vec::new(),
        }
    }

    fn read(world: &World, version: Version) -> Result<Self> {
        let mut read = world.read_columns(
            version,
            &columns([Saver::schema(), Office::schema(), Letter::schema()]),
        )?;
        let savers = read.table::<Saver>();
        let offices = read.table::<Office>();
        let letters = read.table::<Letter>();
        Ok(Self {
            savers: (0..savers.cells.rows)
                .map(|row| SaverCells {
                    number: savers.number(row),
                    purse: savers.purse(row),
                    visits: savers.visits(row),
                    office: savers.office(row),
                    tray: std::array::from_fn(|slot| savers.tray(row, slot)),
                })
                .collect(),
            offices: (0..offices.cells.rows)
                .map(|row| OfficeCells {
                    cash: offices.cash(row),
                    staff: offices.staff(row),
                })
                .collect(),
            letters: (0..letters.cells.rows)
                .map(|row| letters.saver(row))
                .collect(),
        })
    }

    fn visit(&mut self, terms: Terms) {
        let visiting = self.savers.iter_mut().enumerate();
        visiting
            .filter(|(row, _)| row.is_multiple_of(terms.every as usize))
            .for_each(|(row, saver)| {
                saver.purse += u64::from(terms.gift) + row as u64;
                saver.visits += 1;
            });
    }

    fn fill_trays(&mut self, terms: Terms) {
        self.savers.iter_mut().enumerate().for_each(|(row, saver)| {
            saver.tray[(row + terms.gift as usize) % SLOTS] =
                match row.is_multiple_of(terms.every as usize) {
                    true => u64::from(terms.gift) | (row as u64) << u32::BITS,
                    false => 0,
                };
        });
    }

    fn count_deposits(&mut self) {
        let savers = &self.savers;
        self.offices
            .iter_mut()
            .enumerate()
            .for_each(|(row, office)| {
                let held = savers.iter().filter(|saver| saver.office as usize == row);
                office.staff = held.clone().count() as u32;
                office.cash = held.fold(office.cash, |cash, saver| cash.wrapping_add(saver.purse));
            });
    }
}

fn letters(device: &Device, savers: &[u32]) -> TableStore {
    TableStore::filled::<Letter, LetterMirror, _>(device, savers, |letters, row, &saver| {
        letters.set_saver(row, saver);
    })
}

fn bank(device: &Device) -> World {
    let mut world = World::holding(device, []);
    let extents = Extents::default();
    world.keep(Store::laid(
        device,
        BANK,
        [
            Plot::of::<Saver>(&extents, SAVERS),
            Plot::of::<Office>(&extents, OFFICES).holding(OFFICES + 2),
        ],
    ));
    world.keep(letters(device, &[]));
    let opening = Books::opening();
    world.fill::<Saver>(|savers, row| {
        savers.set_purse(row, opening.savers[row].purse);
        savers.set_office(row, opening.savers[row].office);
    });
    world.save();
    world
}

#[test]
fn tables_in_one_buffer_run_save_and_rewind_together_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    let mut books = Books::opening();
    assert!(same_buffer(
        &world.table(Saver::NAME).buffer,
        &world.table(Office::NAME).buffer
    ));
    assert!(world.table(Office::NAME).base > 0);
    assert!(Books::read(&world, Version::Live)? == books);
    let terms = Terms { gift: 9, every: 3 };
    world.tune(terms);
    world.play().run(visit_office).run(count_deposits);
    books.visit(terms);
    books.count_deposits();
    world.save();
    assert!(Books::read(&world, Version::Audited)? == books);
    world
        .play()
        .run(visit_office)
        .run(fill_tray)
        .run(break_bank);
    assert!(world.check().is_err());
    assert!(Books::read(&world, Version::Audited)? == books);
    world.rewind();
    world.check()?;
    assert!(Books::read(&world, Version::Live)? == books);
    Ok(())
}

fn launches(device: &Device, label: &str) -> u64 {
    let costs = device.meter.costs();
    let named = costs.iter().filter(|(name, _)| name.contains(label));
    named.map(|(_, cost)| cost.groups).sum()
}

#[test]
fn a_save_looks_only_at_what_was_written_since_the_last_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    world.grow([Growth::to::<Saver>(40_000)]);
    world.save();
    world.tune(Terms { gift: 1, every: 1 });
    let mut saving = |rules: fn(&World)| {
        rules(&world);
        device.meter.start(Metering::Launches);
        world.save();
        let groups = launches(&device, "save_changed_blocks") + launches(&device, "copy_words");
        device.meter.start(Metering::Off);
        groups
    };
    assert_eq!(saving(|_| ()), 0);
    let visited = saving(|world| {
        world.play().run(visit_office);
    });
    let filled = saving(|world| {
        world.play().run(fill_tray);
    });
    assert!(
        0 < visited && 2 * visited < filled,
        "{visited} and {filled}"
    );
    assert_eq!(saving(|_| ()), 0);
    Ok(())
}

#[test]
fn kept_tables_join_change_and_leave_while_a_world_runs_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    let clerks = |rows: u32| {
        TableStore::filled::<Clerk, ClerkMirror, _>(&device, 0..rows, |clerks, row, office| {
            clerks.set_office(row, office + 10);
        })
    };
    let offices = |world: &World, version| -> Result<Vec<u32>> {
        let mut read = world.read_columns(version, &[clerk::office::ID])?;
        let clerks = read.table::<Clerk>();
        Ok((0..clerks.cells.rows)
            .map(|row| clerks.office(row))
            .collect())
    };
    world.keep(clerks(3));
    assert!(offices(&world, Version::Audited).is_err());
    world.rewind();
    assert!(!world.tables.contains_key(Clerk::NAME));
    world.keep(clerks(3));
    world.save();
    world.keep(clerks(400));
    assert_eq!(offices(&world, Version::Live)?.len(), 400);
    assert_eq!(offices(&world, Version::Audited)?, [10, 11, 12]);
    world.rewind();
    assert_eq!(offices(&world, Version::Live)?, [10, 11, 12]);
    world.adopt([TableStore::numbered::<Crowd>(&device, 4)]);
    assert!(world.read_columns(Version::Audited, &[]).is_ok());
    assert_eq!(world.policies.resets.len(), 1);
    world.keep(Store::laid(
        &device,
        BANK,
        [Plot::of::<Saver>(&Extents::default(), 5)],
    ));
    assert!(!world.tables.contains_key(Office::NAME));
    world.rewind();
    assert!(Books::read(&world, Version::Live)? == Books::opening());
    Ok(())
}

struct Crowd;

impl TableName for Crowd {
    const NAME: &'static str = "Crowd";
}

#[test]
fn stores_grow_in_their_spare_room_or_move_to_a_wider_buffer_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    let mut books = Books::opening();
    world.play().run(count_deposits);
    books.count_deposits();
    let before = world.table(Saver::NAME).buffer.clone();
    let roomy = [Growth::to::<Saver>(510), Growth::to::<Office>(OFFICES + 2)];
    assert_eq!(world.growth_bytes(&roomy), 0);
    world.grow(roomy);
    assert!(same_buffer(&before, &world.table(Saver::NAME).buffer));
    let wide = [
        Growth::to::<Saver>(700),
        Growth::to::<Office>(20).holding(64),
    ];
    let words = world.table(Saver::NAME).layout.row_words()
        * wide[0].capacity(world.table(Saver::NAME))
        + world.table(Office::NAME).layout.row_words() * 64;
    assert!(world.growth_bytes(&wide) >= 4 * words as u64);
    world.grow(wide);
    let held = world.table(Saver::NAME).buffer.meta.num_elements();
    assert_eq!(held, words.next_multiple_of(4));
    assert!(world.table(Saver::NAME).stride > 700);
    books.savers.extend((SAVERS..700).map(|row| SaverCells {
        number: row as u64 + 1,
        ..SaverCells::default()
    }));
    books.offices.resize(20, OfficeCells::default());
    assert!(Books::read(&world, Version::Live)? == books);
    assert!(Books::read(&world, Version::Audited)? == Books::opening());
    world.play().run(count_deposits);
    books.count_deposits();
    assert!(Books::read(&world, Version::Live)? == books);
    world.save();
    assert!(Books::read(&world, Version::Audited)? == books);
    let kept = world.table(Saver::NAME).buffer.clone();
    world.grow([Growth::to::<Saver>(4000)]);
    world.play().run(break_bank);
    world.rewind();
    assert!(same_buffer(&kept, &world.table(Saver::NAME).buffer));
    assert!(Books::read(&world, Version::Live)? == books);
    Ok(())
}

#[test]
fn chosen_columns_are_read_without_the_others_on_gpu() -> Result<()> {
    let device = device(64)?.metered();
    let mut world = bank(&device);
    world.tune(Terms { gift: 2, every: 2 });
    world.play().run(visit_office);
    let before = device.readbacks.bytes();
    let chosen = [office::staff::ID, saver::visits::ID, saver::office::ID];
    let mut live = world.read_columns(Version::Live, &chosen)?;
    let words = 2 * world.table(Saver::NAME).stride + world.table(Office::NAME).stride;
    assert_eq!(device.readbacks.bytes() - before, 4 * words as u64);
    let live = live.table::<Saver>();
    let audited = world.read_audited::<Saver>()?;
    (0..SAVERS).for_each(|row| {
        assert_eq!(live.visits(row), u32::from(row % 2 == 0));
        assert_eq!(live.office(row), (row * 5 % OFFICES) as u32);
        assert_eq!(audited.visits(row), 0);
        assert_eq!(audited.purse(row), (row as u64) << (row % 30));
    });
    Ok(())
}

#[test]
fn rules_look_at_the_audited_day_beside_the_live_one_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    world.tune(Terms { gift: 6, every: 1 });
    world.play().run(visit_office);
    let mut books = Books::opening();
    let recalled = world.recall::<Saver>()?;
    let mut past = world.beside(recalled.tables().iter().cloned());
    past.faults = device.tensor(&vec![0; world.fault_kinds.words()]);
    past.play().run(count_deposits);
    books.count_deposits();
    let offices = past.read::<Office>()?;
    let counted = (0..OFFICES).map(|row| offices.cash(row));
    assert!(counted.eq(books.offices.iter().map(|office| office.cash)));
    past.play().run(break_bank);
    assert!(past.check().is_err());
    world.check()?;
    assert!(Books::read(&world, Version::Audited)? == Books::opening());
    assert!(world.recall::<Crowd>().is_err());
    Ok(())
}

#[test]
fn a_save_believes_the_footprint_it_was_given_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    let mut books = Books::opening();
    world.follow::<Trays>();
    world.play().run(trace_trays);
    for (gift, every) in [(3, 401), (4, 499), (9, 1), (5, 251), (5, 1)] {
        let terms = Terms { gift, every };
        world.play().tune(terms).run(fill_tray);
        books.fill_trays(terms);
        world.retrace::<Trays>();
        world.play().run(trace_trays);
        world.save();
        assert!(Books::read(&world, Version::Audited)? == books);
    }
    let terms = Terms { gift: 8, every: 1 };
    world.play().tune(terms).run(fill_tray);
    world.retrace::<Trays>();
    world.save();
    let audited = Books::read(&world, Version::Audited)?;
    books.fill_trays(terms);
    match device.capabilities.plane_ops {
        PlaneOps::Supported => assert!(audited != books),
        PlaneOps::Unsupported => assert!(audited == books),
    }
    world.play().tune(terms).run(fill_tray);
    world.save();
    assert!(Books::read(&world, Version::Audited)? == books);
    Ok(())
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct Rate {
    percent: u32,
}

impl Constant for Rate {}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct Notice {
    words: Words,
}

impl Resource for Notice {
    const NAME: &'static str = "notice";

    fn standing() -> Option<NoticeCompilationArg> {
        Some(NoticeCompilationArg {
            words: Words::standing(),
        })
    }
}

struct Quotes;

impl Sheet for Quotes {}

#[system(over = Office)]
fn quote(
    id: RowId,
    rate: Config<Rate>,
    notice: Res<Notice>,
    terms: Terms,
    mut quotes: Fill<Quotes>,
) {
    let posted = notice.get().words.get(id.row);
    quotes.fill(0u32, ticks(posted * rate.value.percent + terms.gift, 0));
}

#[system(over = Office)]
fn hire(mut office: OfficeRow, rate: Config<Rate>, notice: Res<Notice>, terms: Terms) {
    let posted = notice.get().words.get(office.id().row());
    office.set_staff(posted * rate.value.percent + terms.gift);
}

#[system(over = Office)]
fn raise_notice(id: RowId, mut notice: ResMut<Notice>) {
    let posted = notice.value.words.get(id.row);
    notice.value.words.set(id.row, posted + 1);
}

fn noticed(device: &Device, world: &mut World, posted: u32) {
    let words = device.tensor(&[posted; OFFICES]);
    world.supply::<Notice>(move || NoticeLaunch {
        words: words.buffer_arg(),
    });
}

#[test]
fn what_a_world_supplies_reaches_every_launch_and_yields_to_a_play_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    noticed(&device, &mut world, 5);
    world
        .supply::<Rate>(|| RateLaunch { percent: 10 })
        .tune(Terms { gift: 3, every: 1 });
    let staff = |world: &World| -> Result<u32> {
        let offices = world.read::<Office>()?;
        assert!((1..OFFICES).all(|row| offices.staff(row) == offices.staff(0)));
        Ok(offices.staff(0))
    };
    world.launch(&[world.instance(hire)]);
    assert_eq!(staff(&world)?, 53);
    let cheap = || RateLaunch { percent: 2 };
    world.play().supply::<Rate>(cheap).run(hire);
    assert_eq!(staff(&world)?, 13);
    let mut elsewhere = world.beside([]);
    noticed(&device, &mut elsewhere, 7);
    elsewhere.tune(Terms { gift: 0, every: 1 });
    elsewhere.play().run(hire);
    assert_eq!(staff(&world)?, 70);
    world.play().run(hire);
    assert_eq!(staff(&world)?, 53);
    let mut schedule = Schedule::<World>::default();
    schedule.stage("hire", hire);
    schedule.compile(&world)?.run(&mut elsewhere)?;
    assert_eq!(staff(&world)?, 70);
    let plays = [
        world.play(),
        world.play().supply::<Rate>(cheap),
        world.play(),
        elsewhere.play(),
        world.play().supply::<Rate>(|| RateLaunch { percent: 1 }),
    ];
    let together = Play::together(&plays);
    device.meter.start(Metering::Launches);
    together.run(quote).run(raise_notice);
    let costs = device.meter.costs();
    device.meter.start(Metering::Off);
    assert_eq!(costs["quote"].launches, 3);
    assert_eq!(costs["raise_notice"].launches, plays.len() as u64);
    let quoted = plays
        .iter()
        .map(|play| Ok(decode(&device.read(&play.sheet::<Quotes>())?)[0]))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(quoted, [53, 13, 53, 70, 8].map(|one| one * OFFICES as u64));
    world.play().run(hire);
    assert_eq!(staff(&world)?, 93);
    drop(plays);
    world.withdraw::<Rate>();
    assert!(!world.supplies(crate::system::ConfigId::of::<Rate>()));
    Ok(())
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct Desks {
    words: Words,
}

impl Resource for Desks {
    const NAME: &'static str = "desks";
    const COLUMNS: &'static [ColumnId] = &[clerk::office::ID];

    fn standing() -> Option<DesksCompilationArg> {
        Some(DesksCompilationArg {
            words: Words::standing(),
        })
    }
}

#[system(over = Clerk)]
fn shift_desks(id: RowId, mut desks: ResMut<Desks>) {
    let held = desks.value.words.get(id.row);
    desks.value.words.set(id.row, held + 1);
}

#[system(over = Office)]
fn count_desks(id: RowId, desks: Res<Desks>, mut quotes: Fill<Quotes>) {
    quotes.fill(0u32, ticks(desks.get().words.get(id.row % 3), 0));
}

#[test]
fn a_supply_over_a_table_follows_it_and_its_writes_are_saved_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    let clerks = |first: u32, rows: u32| {
        TableStore::filled::<Clerk, ClerkMirror, _>(
            &device,
            first..first + rows,
            |clerks, row, office| clerks.set_office(row, office),
        )
    };
    let desks = |world: &World, version| -> Result<Vec<u32>> {
        let mut held = world.read_columns(version, &[clerk::office::ID])?;
        let held = held.table::<Clerk>();
        Ok((0..held.cells.rows).map(|row| held.office(row)).collect())
    };
    world.keep(clerks(10, 3));
    world.supply_over::<Clerk, Desks>(|clerks| DesksLaunch {
        words: clerks.buffer.buffer_arg(),
    });
    world.save();
    world.play().run(shift_desks);
    assert_eq!(desks(&world, Version::Live)?, [11, 12, 13]);
    assert_eq!(desks(&world, Version::Audited)?, [10, 11, 12]);
    world.save();
    assert_eq!(desks(&world, Version::Audited)?, [11, 12, 13]);
    world.grow([Growth::to::<Clerk>(400)]);
    world.play().run(shift_desks);
    let grown = desks(&world, Version::Live)?;
    assert_eq!(grown[..4], [12, 13, 14, 1]);
    assert!(grown[4..].iter().all(|&desk| desk == 1));
    world.rewind();
    assert_eq!(desks(&world, Version::Live)?, [11, 12, 13]);
    world.play().run(shift_desks);
    assert_eq!(desks(&world, Version::Live)?, [12, 13, 14]);
    let elsewhere = world.beside([clerks(100, 3)]);
    elsewhere.play().run(shift_desks);
    assert_eq!(desks(&elsewhere, Version::Live)?, [101, 102, 103]);
    assert_eq!(desks(&world, Version::Live)?, [12, 13, 14]);
    let plays = [world.play(), elsewhere.play(), world.play()];
    Play::together(&plays).run(count_desks);
    let counted = plays
        .iter()
        .map(|play| Ok(decode(&device.read(&play.sheet::<Quotes>())?)[0]))
        .collect::<Result<Vec<_>>>()?;
    let expected = |desks: [u64; 3]| (0..OFFICES).map(|row| desks[row % 3]).sum::<u64>();
    let here = expected([12, 13, 14]);
    assert_eq!(counted, [here, expected([101, 102, 103]), here]);
    Ok(())
}

#[test]
fn a_store_is_read_whole_as_it_lies_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = bank(&device);
    let whole = |world: &World, version| -> Result<Vec<u32>> {
        let mut read =
            world.read_columns(version, &columns([Saver::schema(), Office::schema()]))?;
        let savers = read.table::<Saver>().cells.words;
        Ok([savers, read.table::<Office>().cells.words].concat())
    };
    let opening = world.read_store::<Office>(Version::Live)?;
    assert_eq!(opening, whole(&world, Version::Live)?);
    world.grow([Growth::to::<Saver>(700), Growth::to::<Office>(OFFICES + 1)]);
    world.tune(Terms { gift: 2, every: 1 });
    world.play().run(visit_office);
    let live = world.read_store::<Saver>(Version::Live)?;
    assert!(live.len() > opening.len());
    assert_eq!(live, whole(&world, Version::Live)?);
    assert_eq!(world.read_store::<Saver>(Version::Audited)?, opening);
    assert!(world.read_store::<Letter>(Version::Live)?.len() < opening.len());
    Ok(())
}

struct Village {
    world: World,
    arrivals: Vec<usize>,
}

impl Driver for Village {
    fn world(&self) -> &World {
        &self.world
    }
}

const CRASH: u32 = 2;

#[system(over = Saver)]
fn audit_savers(mut saver: SaverRow, clock: Clock, mut faults: Faults) {
    let visits = saver.visits();
    saver.set_visits(visits + 100);
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        clock.day() == comptime!(CRASH) && saver.id().row() == 0,
    );
}

fn welcome(village: &mut Village) -> Result<()> {
    let visits = village
        .world
        .read_columns(Version::Live, &[saver::visits::ID])?
        .table::<Saver>();
    let rows = village.world.rows::<Saver>();
    let busy = (0..rows).filter(|&row| visits.visits(row) % 100 > 0);
    let arrivals = busy.count() * (village.world.moment.day as usize + 1);
    village.arrivals.push(arrivals);
    village.world.grow([Growth::to::<Saver>(rows + arrivals)]);
    Ok(())
}

impl Village {
    fn day(&mut self, schedule: &CompiledSchedule<Self>) -> Result<()> {
        self.world.clear_faults();
        let outcome = schedule
            .run_phase("work", self)
            .and_then(|()| {
                let worked = self.world.read::<Saver>()?;
                let terms = Terms {
                    gift: worked.visits(0),
                    every: 5,
                };
                self.world.tune(terms);
                schedule.run_phase("evening", self)
            })
            .and_then(|()| self.world.check());
        match &outcome {
            Ok(()) => {
                self.world.moment.day += 1;
                self.world.save();
            }
            Err(_) => self.world.rewind(),
        }
        outcome
    }
}

#[test]
fn a_program_drives_its_own_day_with_growth_and_a_fault_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut village = Village {
        world: bank(&device),
        arrivals: Vec::new(),
    };
    village.world.tune(Terms { gift: 0, every: 5 });
    let mut schedule = Schedule::<Village>::default();
    schedule
        .resolve_conflicts(ConflictRule::Registration)
        .phases(["work", "evening"])
        .stage("visit_office", visit_office)
        .during("work")
        .stage("welcome", HostStage::open(welcome))
        .during("evening")
        .stage("count_deposits", count_deposits)
        .during("evening")
        .stage("fill_tray", fill_tray)
        .during("evening")
        .stage("audit_savers", audit_savers)
        .during("evening");
    let schedule = schedule.compile(&village.world)?;
    village.day(&schedule)?;
    village.day(&schedule)?;
    let rows = SAVERS + village.arrivals.iter().sum::<usize>();
    assert_eq!(village.arrivals.len(), 2);
    assert_eq!(village.world.rows::<Saver>(), rows);
    let before = Books::read(&village.world, Version::Live)?;
    assert!(Books::read(&village.world, Version::Audited)? == before);
    let error = village.day(&schedule).unwrap_err().to_string();
    assert_eq!(error, "day 2 raised ArithmeticOverflow");
    assert_eq!(village.arrivals.len(), 3);
    assert!(village.arrivals[2] > 0);
    assert_eq!(village.world.moment.day, 2);
    assert_eq!(village.world.rows::<Saver>(), rows);
    assert!(Books::read(&village.world, Version::Live)? == before);
    village.world.check()?;
    village.world.moment.day = 3;
    village.day(&schedule)?;
    assert_eq!(village.world.rows::<Saver>(), rows + village.arrivals[3]);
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

    fn terms(&mut self) -> Terms {
        Terms {
            gift: 1 + self.below(1000) as u32,
            every: 1 + self.below(90) as u32,
        }
    }
}

struct Trial {
    world: World,
    live: Books,
    audited: Books,
    next: [u64; 2],
}

impl Trial {
    fn new(device: &Device) -> Self {
        let mut world = bank(device);
        world.follow::<Trays>();
        Self {
            world,
            live: Books::opening(),
            audited: Books::opening(),
            next: [SAVERS as u64 + 1; 2],
        }
    }

    fn work(&mut self, dice: &mut Dice) {
        let terms = dice.terms();
        let play = self.world.play().tune(terms);
        match dice.below(3) {
            0 => {
                play.run(visit_office);
                self.live.visit(terms);
            }
            1 => {
                play.run(fill_tray);
                self.live.fill_trays(terms);
            }
            _ => {
                play.run(count_deposits);
                self.live.count_deposits();
            }
        }
    }

    fn settle(&mut self, savers: impl Iterator<Item = SaverCells>) {
        let next = &mut self.next[0];
        self.live.savers.extend(savers.map(|saver| {
            *next += 1;
            SaverCells {
                number: *next - 1,
                ..saver
            }
        }));
    }

    fn grow(&mut self, dice: &mut Dice) {
        let most = [3, 80, 900][dice.below(3)];
        let added = 1 + dice.below(most);
        let savers = Growth::to::<Saver>(self.live.savers.len() + added);
        let offices = self.live.offices.len() + dice.below(3);
        let savers = match dice.below(3) {
            0 => savers.holding(savers.rows + dice.below(700)),
            _ => savers,
        };
        self.world.grow([savers, Growth::to::<Office>(offices)]);
        self.settle((0..added).map(|_| SaverCells::default()));
        self.live.offices.resize(offices, OfficeCells::default());
    }

    fn append(&mut self, dice: &mut Dice) {
        let more = (0..1 + dice.below(60))
            .map(|row| SaverCells {
                purse: dice.below(1 << 30) as u64,
                office: (row % self.live.offices.len()) as u32,
                ..SaverCells::default()
            })
            .collect::<Vec<_>>();
        self.world
            .append(&TableStore::filled::<Saver, SaverMirror, _>(
                &self.world.device,
                &more,
                |savers, row, saver| {
                    savers.set_purse(row, saver.purse);
                    savers.set_office(row, saver.office);
                },
            ));
        self.settle(more.into_iter());
    }

    fn amend(&mut self, dice: &mut Dice) {
        let rows = (0..self.live.savers.len())
            .filter(|_| dice.below(9) == 0)
            .collect::<Vec<_>>();
        let values = rows
            .iter()
            .map(|_| dice.below(1 << 40) as u64)
            .collect::<Vec<_>>();
        rows.iter()
            .zip(&values)
            .for_each(|(&row, &value)| self.live.savers[row].purse = value);
        let purses = Excerpt::new(
            self.world.table(Saver::NAME),
            rows.iter().map(|&row| row as u32).collect(),
            |column| column == saver::purse::ID,
        );
        let patches = purses.written(&values).collect::<Vec<_>>();
        self.world.amend::<Saver>(&patches);
    }

    fn write_letters(&mut self, dice: &mut Dice) {
        self.live.letters = (0..dice.below(300))
            .map(|_| dice.below(SAVERS) as u32)
            .collect();
        self.world
            .keep(letters(&self.world.device, &self.live.letters));
    }

    fn save(&mut self, dice: &mut Dice) {
        if dice.below(2) == 0 {
            self.world.retrace::<Trays>();
            self.world.play().run(trace_trays);
        }
        self.world.save();
        self.audited = self.live.clone();
        self.next[1] = self.next[0];
    }

    fn fail(&mut self, dice: &mut Dice) {
        self.work(dice);
        self.world.play().run(break_bank);
        assert!(self.world.check().is_err());
        self.world.rewind();
        self.live = self.audited.clone();
        self.next[0] = self.next[1];
    }

    fn step(&mut self, dice: &mut Dice) -> Result<()> {
        match dice.below(12) {
            0..4 => self.work(dice),
            4..6 => self.grow(dice),
            6 => self.append(dice),
            7 => self.amend(dice),
            8 => self.write_letters(dice),
            9..11 => self.save(dice),
            _ => self.fail(dice),
        }
        self.world.check()
    }
}

#[test]
fn random_growth_writes_saves_and_rewinds_match_a_host_model_on_gpu() -> Result<()> {
    let plain = {
        let mut device = device(64)?;
        device.capabilities.plane_ops = PlaneOps::Unsupported;
        device
    };
    let spread = {
        let mut device = device(64)?;
        device.capabilities.platform = Platform::Wgpu;
        device
    };
    [
        (device(64)?, 11),
        (device(64)?, 12),
        (plain, 13),
        (spread, 14),
    ]
    .into_iter()
    .try_for_each(|(device, seed)| {
        let mut dice = Dice {
            state: 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed),
        };
        let mut trial = Trial::new(&device);
        (0..80).try_for_each(|step| {
            trial.step(&mut dice)?;
            let live = Books::read(&trial.world, Version::Live)?;
            let audited = Books::read(&trial.world, Version::Audited)?;
            assert!(live == trial.live, "seed {seed} step {step}: live");
            assert!(audited == trial.audited, "seed {seed} step {step}: audited");
            Ok(())
        })
    })
}
