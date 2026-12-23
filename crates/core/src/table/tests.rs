use crate::{
    Ticks,
    play::Play,
    system,
    system::{Reach, SystemSpec},
    table,
    table::{
        At, ColumnId, ColumnMarker, Extents, Key, KeyCount, Ref, Run, Table, TableName, Unique,
    },
    world::{Plot, Store, TableStore, Version, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    storage::words::{plus, ticks},
    testing::device,
};
use cubecl::prelude::*;
use std::collections::BTreeSet;

const PEOPLE: usize = 40;
const ORIGIN: usize = 12;
const LATER: usize = 30;
const PROBES: [(u32, u32); 8] = [
    (0, 0),
    (5, 1),
    (7, 2),
    (ORIGIN as u32, 6),
    (PEOPLE as u32 - 1, 5),
    (PEOPLE as u32 - 1, 7),
    (PEOPLE as u32, 0),
    (u32::MAX, 1),
];

pub struct Good;

impl Key for Good {
    const COUNT: KeyCount = KeyCount::Fixed(2);
}

#[table]
pub struct Person {
    cash: Ticks,
    #[run(Tally, 3)]
    first: Ticks,
    #[run(Pair, 2)]
    second: Ticks,
    third: Ticks,
    stock: Indexed<Good, Ticks>,
    shift: Ticks,
}

#[table(within = Person)]
pub struct Shop {
    price: Ticks,
    sold: u32,
    rent: Ticks,
}

pub struct Later;

impl TableName for Later {
    const NAME: &'static str = "Later";
}

#[table]
pub struct Probe {
    target: u32,
    index: u32,
    #[run(Marks, 2)]
    low: u32,
    high: u32,
    tally: Ticks,
    cell: Ticks,
    price: Ticks,
}

#[system(over = Person)]
fn shift_tallies(mut person: PersonRow) {
    let at = At::<Tally>::new(person.id().row() % 3);
    let held = person.tally(at);
    person.add_tally(at, ticks(10, 0));
    person.set_pair(At::<Pair>::new(1u32), held);
    let first = person.view().tally(At::<Tally>::new(0u32));
    person.set_cash(first);
}

#[system(over = Person)]
fn copy_by_id(mut person: PersonRow) {
    let stock = person
        .view()
        .column::<Ticks>(comptime!(person::stock::ID), 1u32);
    person.set_column::<Ticks>(comptime!(person::cash::ID), 0u32, stock);
    person.add_shift(ticks(1, 0));
}

#[system(over = Probe)]
fn probe_people(mut probe: ProbeRow, people: Persons, shops: Shops) {
    let target = Ref::<Person>::new(probe.target());
    let person = people.at(target);
    probe.set_tally(person.tally(At::<Tally>::new(probe.index() % 3)));
    probe.set_cell(person.by_index(probe.index()));
    probe.set_price(shops.of(target).price());
    probe.add_marks(At::<Marks>::new(probe.index() % 2), 3u32);
}

#[system(over = Person)]
fn pass_tallies(mut person: PersonRow, people: Persons) {
    let next = (person.id().row() + 1) % comptime!(PEOPLE as u32);
    let seen = people.at(Ref::<Person>::new(next));
    for at in 0..3u32 {
        person.set_tally(At::<Tally>::new(at), seen.tally(At::<Tally>::new(at)));
    }
}

#[system(over = Person)]
fn price_shops(mut person: PersonRow, shops: Shops) {
    let row = person.id().row();
    let mut shop = shops.beside(&person);
    shop.add_price(ticks(row + 1, 0));
    shop.set_sold(row);
    let seen = shops.of(person.id());
    person.set_cash(seen.rent());
    person.set_third(seen.price());
}

#[system(over = Person)]
fn claim_neighbour(person: PersonRow, shops: Shops) {
    let next = (person.id().row() + 1) % comptime!(PEOPLE as u32);
    let mut shop = shops.claim_of(Unique::<Person>::assume(Ref::<Person>::new(next)));
    shop.add_price(ticks(1, 0));
}

#[system(over = Person)]
fn pick_cells(person: PersonRow, shops: Shops) {
    let row = person.id().row();
    let shop = shops.beside(&person);
    let seen = person
        .pick(person::cash::ID, 0u32)
        .or(row % 2 == 0, &shop.pick(shop::price::ID, 0u32))
        .or(row % 3 == 0, &person.pick(person::third::ID, 0u32))
        .get::<Ticks>();
    let mut target = person
        .pick(person::shift::ID, 0u32)
        .or(row % 2 == 1, &shop.pick(shop::rent::ID, 0u32));
    target.set::<Ticks>(seen);
}

#[system(over = Person)]
fn name_a_cell(mut person: PersonRow) {
    person.pick(person::second::ID, 0u32);
    person.add_cash(ticks(1, 0));
}

#[system(over = Probe)]
fn pick_across_stores(probe: ProbeRow, people: Persons) {
    let row = probe.id().row();
    let person = people.claim(Unique::<Person>::assume(Ref::<Person>::new(row)));
    let mut picked = probe
        .pick(probe::price::ID, 0u32)
        .or(row % 3 == 1, &person.pick(person::cash::ID, 0u32))
        .or(row % 3 == 2, &probe.pick(probe::cell::ID, 0u32));
    let seen = picked.get::<Ticks>();
    picked.set::<Ticks>(plus(seen, ticks(row + 1, 0u32)).value);
}

#[system(over = Person)]
fn look_back(mut person: PersonRow, people: Persons, shops: Shops) {
    let own = person.id();
    person.add_cash(ticks(1, 0));
    person.add_shift(ticks(1, 0));
    shops.beside(&person).add_price(ticks(1, 0));
    let live = people.live(own);
    person.set_first(people.at(own).cash());
    person.set_second(live.cash());
    person.set_third(live.shift());
    person.set_stock(At::<Good>::new(0u32), shops.live_of(own).price());
}

#[system(over = Shop)]
fn pay_owner(mut person: PersonRow, shop: ShopRow, shops: Shops) {
    person.add_cash(shop.price());
    person.set_shift(ticks(shops.base(shop.id()).row(), 0));
}

#[system(over = Later)]
fn pay_later(mut person: PersonRow) {
    person.add_cash(ticks(5, 0));
}

fn opening(row: usize) -> [u64; 7] {
    let row = row as u64;
    [
        0,
        100 * row + 1,
        100 * row + 2,
        100 * row + 3,
        1000 * row,
        1000 * row + 1,
        3 * row + 7,
    ]
}

fn shop_price(shop: usize) -> u64 {
    5000 + shop as u64
}

fn shop_rent(shop: usize) -> u64 {
    7000 + shop as u64
}

fn world(device: &Device) -> World {
    let extents = Extents::default();
    let store = Store::laid(
        device,
        Person::NAME,
        [
            Plot::of::<Person>(&extents, PEOPLE),
            Plot::of::<Shop>(&extents, PEOPLE - ORIGIN).from_row(ORIGIN),
        ],
    );
    let probes = TableStore::filled::<Probe, ProbeMirror, _>(
        device,
        PROBES,
        |probes, row, (target, index)| {
            probes.set_target(row, target);
            probes.set_index(row, index);
        },
    );
    let later = TableStore::numbered::<Later>(device, PEOPLE - LATER).from_row(LATER);
    let mut world = World::holding(
        device,
        store.tables().iter().cloned().chain([probes, later]),
    );
    world.fill::<Person>(|people, row| {
        let [cash, first, second, third, stock, more, shift] = opening(row);
        people.set_cash(row, cash);
        people.set_first(row, first);
        people.set_second(row, second);
        people.set_third(row, third);
        people.set_stock(row, 0, stock);
        people.set_stock(row, 1, more);
        people.set_shift(row, shift);
    });
    world.fill::<Shop>(|shops, row| {
        shops.set_price(row, shop_price(row));
        shops.set_rent(row, shop_rent(row));
    });
    world
}

fn cells(people: &PersonMirror, row: usize) -> [u64; 7] {
    [
        people.cash(row),
        people.first(row),
        people.second(row),
        people.third(row),
        people.stock(row, 0),
        people.stock(row, 1),
        people.shift(row),
    ]
}

fn changed_only(world: &World, before: &[u32], columns: &[ColumnId]) -> Result<()> {
    let after = world.read_store::<Person>(Version::Live)?;
    let held = |word: usize| {
        columns.iter().any(|&column| {
            let table = world.table(column.table);
            let span = table.layout.span(column);
            span.starts(table.stride).any(|start| {
                let start = table.base + start;
                (start..start + table.rows * span.words as usize).contains(&word)
            })
        })
    };
    let stray = (0..after.len()).find(|&word| before[word] != after[word] && !held(word));
    assert_eq!(stray, None, "a word outside the written columns changed");
    Ok(())
}

fn touched(touches: &[crate::system::Touch]) -> BTreeSet<(ColumnId, bool)> {
    touches
        .iter()
        .map(|touch| (touch.column, touch.reach == Reach::Own))
        .collect()
}

#[test]
fn a_run_is_a_block_of_its_columns_cells() {
    let layout = Person::schema().layout(&Extents::default());
    [Tally::RUN, Pair::RUN].into_iter().for_each(|run| {
        let first = layout.span(run.first());
        run.columns.iter().enumerate().for_each(|(at, &column)| {
            assert_eq!(
                first.word(64, 3, [at, 0]),
                layout.span(column).word(64, 3, [0, 0])
            );
        });
    });
    assert_eq!(Tally::RUN.columns.len(), 3);
    assert_eq!(<Pair as Key>::COUNT, KeyCount::Fixed(2));
}

#[test]
#[should_panic(expected = "the run Broken is not a block of single cells")]
fn a_run_with_a_gap_is_refused_when_laid_out() {
    let schema = Person::schema();
    let broken = crate::table::TableSchema {
        runs: vec![Run {
            name: "Broken",
            columns: &[person::cash::ID, person::second::ID],
        }],
        ..schema
    };
    broken.layout(&Extents::default());
}

#[test]
#[should_panic(expected = "the run Keyed is not a block of single cells")]
fn a_run_over_a_keyed_column_is_refused_when_laid_out() {
    let broken = crate::table::TableSchema {
        runs: vec![Run {
            name: "Keyed",
            columns: &[person::third::ID, person::stock::ID],
        }],
        ..Person::schema()
    };
    broken.layout(&Extents::default());
}

#[test]
fn runs_read_and_write_every_column_of_their_block_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    let before = world.read_store::<Person>(Version::Live)?;
    Play::new(&world).run(shift_tallies).run(probe_people);
    let people = world.read::<Person>()?;
    let expected = (0..PEOPLE)
        .map(|row| {
            let mut tallies = [1, 2, 3].map(|at| opening(row)[at]);
            let at = row % 3;
            let held = tallies[at];
            tallies[at] += 10;
            tallies[2] = held;
            let [_, _, _, _, stock, more, shift] = opening(row);
            [
                tallies[0], tallies[0], tallies[1], tallies[2], stock, more, shift,
            ]
        })
        .collect::<Vec<_>>();
    (0..PEOPLE).for_each(|row| assert_eq!(cells(&people, row), expected[row], "row {row}"));
    let probes = world.read::<Probe>()?;
    PROBES
        .iter()
        .enumerate()
        .for_each(|(row, &(target, index))| {
            let tally = expected
                .get(target as usize)
                .map_or(0, |cells| cells[1 + index as usize % 3]);
            assert_eq!(probes.tally(row), tally, "probe {row}");
            let marks = [index % 2 == 0, index % 2 == 1].map(|marked| marked as u32 * 3);
            assert_eq!([probes.low(row), probes.high(row)], marks, "probe {row}");
        });
    changed_only(
        &world,
        &before,
        &[
            person::cash::ID,
            person::first::ID,
            person::second::ID,
            person::third::ID,
            probe::low::ID,
            probe::high::ID,
            probe::tally::ID,
            probe::cell::ID,
            probe::price::ID,
        ],
    )?;
    let spec = SystemSpec::shared(&shift_tallies);
    assert_eq!(
        touched(&spec.writes),
        [
            person::cash::ID,
            person::first::ID,
            person::second::ID,
            person::third::ID
        ]
        .into_iter()
        .map(|column| (column, true))
        .collect()
    );
    Ok(())
}

#[test]
fn rows_are_read_by_column_id_and_by_index_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    Play::new(&world).run(copy_by_id).run(probe_people);
    let people = world.read::<Person>()?;
    let expected = (0..PEOPLE)
        .map(|row| {
            let [_, first, second, third, stock, more, shift] = opening(row);
            [more, first, second, third, stock, more, shift + 1]
        })
        .collect::<Vec<_>>();
    (0..PEOPLE).for_each(|row| assert_eq!(cells(&people, row), expected[row], "row {row}"));
    let probes = world.read::<Probe>()?;
    PROBES
        .iter()
        .enumerate()
        .for_each(|(row, &(target, index))| {
            let cell = expected
                .get(target as usize)
                .and_then(|cells| cells.get(index as usize))
                .copied()
                .unwrap_or(0);
            assert_eq!(probes.cell(row), cell, "probe {row}");
        });
    let reads = touched(&SystemSpec::shared(&probe_people).reads);
    Person::schema().columns.iter().for_each(|column| {
        assert!(reads.contains(&(column.id, false)), "{}", column.id.name);
    });
    let writes = touched(&SystemSpec::shared(&copy_by_id).writes);
    assert_eq!(
        writes,
        [(person::cash::ID, true), (person::shift::ID, true)]
            .into_iter()
            .collect()
    );
    Ok(())
}

#[test]
fn an_overlay_reads_zero_below_its_origin_and_drops_writes_there_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    let before = world.read_store::<Person>(Version::Live)?;
    Play::new(&world).run(price_shops);
    let people = world.read::<Person>()?;
    let shops = world.read::<Shop>()?;
    (0..PEOPLE).for_each(|row| {
        let shop = row.checked_sub(ORIGIN);
        assert_eq!(people.cash(row), shop.map_or(0, shop_rent), "row {row}");
        assert_eq!(people.third(row), shop.map_or(0, shop_price), "row {row}");
    });
    (0..PEOPLE - ORIGIN).for_each(|shop| {
        let owner = ORIGIN + shop;
        assert_eq!(shops.price(shop), shop_price(shop) + owner as u64 + 1);
        assert_eq!(shops.sold(shop), owner as u32);
        assert_eq!(shops.rent(shop), shop_rent(shop));
    });
    changed_only(
        &world,
        &before,
        &[
            person::cash::ID,
            person::third::ID,
            shop::price::ID,
            shop::sold::ID,
        ],
    )?;
    let spec = SystemSpec::shared(&price_shops);
    assert!(touched(&spec.writes).contains(&(shop::price::ID, true)));
    assert_eq!(spec.past, [shop::price::ID]);
    let priced = world.read_store::<Person>(Version::Live)?;
    Play::new(&world).run(claim_neighbour).run(probe_people);
    let claimed = world.read::<Shop>()?;
    (0..PEOPLE - ORIGIN).for_each(|shop| {
        assert_eq!(claimed.price(shop), shops.price(shop) + 1);
    });
    changed_only(
        &world,
        &priced,
        &[
            shop::price::ID,
            probe::tally::ID,
            probe::cell::ID,
            probe::price::ID,
        ],
    )?;
    assert!(
        touched(&SystemSpec::shared(&claim_neighbour).writes).contains(&(shop::price::ID, false))
    );
    let probes = world.read::<Probe>()?;
    PROBES.iter().enumerate().for_each(|(row, &(target, _))| {
        let price = (target as usize)
            .checked_sub(ORIGIN)
            .filter(|&shop| shop < PEOPLE - ORIGIN)
            .map_or(0, |shop| claimed.price(shop));
        assert_eq!(probes.price(row), price, "probe {row}");
    });
    Ok(())
}

#[test]
fn systems_over_an_overlay_take_their_base_row_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    let before = world.read_store::<Person>(Version::Live)?;
    Play::new(&world).run(pay_owner).run(pay_later);
    let people = world.read::<Person>()?;
    (0..PEOPLE).for_each(|row| {
        let shop = row.checked_sub(ORIGIN);
        let later = (row >= LATER) as u64 * 5;
        assert_eq!(
            people.cash(row),
            shop.map_or(0, shop_price) + later,
            "row {row}"
        );
        assert_eq!(
            people.shift(row),
            shop.map_or(opening(row)[6], |_| row as u64),
            "row {row}"
        );
    });
    changed_only(&world, &before, &[person::cash::ID, person::shift::ID])?;
    assert!(touched(&SystemSpec::shared(&pay_later).writes).contains(&(person::cash::ID, true)));
    Ok(())
}

#[test]
fn a_live_view_reads_what_the_launch_has_written_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    Play::new(&world).run(look_back);
    let people = world.read::<Person>()?;
    (0..PEOPLE).for_each(|row| {
        let [cash, _, _, _, _, more, shift] = opening(row);
        let price = row
            .checked_sub(ORIGIN)
            .map_or(0, |shop| shop_price(shop) + 1);
        assert_eq!(
            cells(&people, row),
            [cash + 1, cash, cash + 1, shift + 1, price, more, shift + 1],
            "row {row}"
        );
    });
    let spec = SystemSpec::shared(&look_back);
    assert_eq!(spec.past, [person::cash::ID]);
    let reads = touched(&spec.reads);
    [person::cash::ID, person::shift::ID, shop::price::ID]
        .into_iter()
        .for_each(|column| assert!(reads.contains(&(column, false)), "{}", column.name));
    Ok(())
}

#[test]
fn a_viewed_run_reads_every_column_from_before_the_launch_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    Play::new(&world).run(pass_tallies);
    let people = world.read::<Person>()?;
    (0..PEOPLE).for_each(|row| {
        let next = opening((row + 1) % PEOPLE);
        assert_eq!(
            [people.first(row), people.second(row), people.third(row)],
            [next[1], next[2], next[3]],
            "row {row}"
        );
    });
    assert_eq!(
        SystemSpec::shared(&pass_tallies)
            .past
            .iter()
            .copied()
            .collect::<BTreeSet<_>>(),
        [person::first::ID, person::second::ID, person::third::ID]
            .into_iter()
            .collect()
    );
    Ok(())
}

#[test]
fn a_picked_cell_is_read_and_written_once_wherever_it_lies_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    let before = world.read_store::<Person>(Version::Live)?;
    Play::new(&world).run(pick_cells);
    let people = world.read::<Person>()?;
    let shops = world.read::<Shop>()?;
    let seen = |row: usize| match (row % 3, row % 2, row.checked_sub(ORIGIN)) {
        (0, _, _) => opening(row)[3],
        (_, 0, shop) => shop.map_or(0, shop_price),
        _ => opening(row)[0],
    };
    (0..PEOPLE).for_each(|row| {
        let shift = match row % 2 {
            0 => seen(row),
            _ => opening(row)[6],
        };
        assert_eq!(people.shift(row), shift, "row {row}");
    });
    (0..PEOPLE - ORIGIN).for_each(|shop| {
        let owner = ORIGIN + shop;
        let rent = match owner % 2 {
            1 => seen(owner),
            _ => shop_rent(shop),
        };
        assert_eq!(shops.rent(shop), rent, "shop {shop}");
    });
    changed_only(&world, &before, &[person::shift::ID, shop::rent::ID])?;
    let spec = SystemSpec::shared(&pick_cells);
    assert_eq!(
        touched(&spec.reads),
        [person::cash::ID, person::third::ID, shop::price::ID,]
            .into_iter()
            .map(|column| (column, true))
            .collect()
    );
    assert_eq!(
        touched(&spec.writes),
        [person::shift::ID, shop::rent::ID]
            .into_iter()
            .map(|column| (column, true))
            .collect()
    );
    world.check()?;
    Ok(())
}

#[test]
fn a_cell_that_is_picked_but_never_read_still_has_its_place_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    Play::new(&world).run(name_a_cell);
    world.check()?;
    let people = world.read::<Person>()?;
    (0..PEOPLE).for_each(|row| {
        assert_eq!(people.cash(row), opening(row)[0] + 1, "row {row}");
    });
    let spec = SystemSpec::shared(&name_a_cell);
    assert_eq!(touched(&spec.reads), BTreeSet::new());
    Ok(())
}

#[test]
fn a_pick_reaches_cells_of_two_stores_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = world(&device);
    let cells = || {
        let probes = world.read::<Probe>()?;
        let people = world.read::<Person>()?;
        let row = |row| [probes.price(row), people.cash(row), probes.cell(row)];
        anyhow::Ok((0..PROBES.len()).map(row).collect::<Vec<[u64; 3]>>())
    };
    let before = cells()?;
    Play::new(&world).run(pick_across_stores);
    world.check()?;
    before
        .iter()
        .zip(cells()?)
        .enumerate()
        .for_each(|(row, (before, after))| {
            let expected = std::array::from_fn(|cell| match cell == row % 3 {
                true => before[cell] + row as u64 + 1,
                false => before[cell],
            });
            assert_eq!(after, expected, "row {row}");
        });
    Ok(())
}
