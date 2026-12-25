use super::{Store, TableStore, World, WorldBuilder};
use crate::{
    Ticks, bundle,
    index::{Index, Partition},
    lookup::{Lookup, Numbers},
    parameters,
    stream::Words,
    system,
    system::{Res, RowId, System, SystemParam, Unit},
    table,
    table::{Ref, TableName},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    system::{AccessScope, Grasp, View},
    testing::device,
};
use cubecl::prelude::*;
use std::sync::Arc;

const BAKERS: usize = 5;
const OVENS: usize = 23;
const STALLS: usize = 11;

#[table]
pub struct Baker {
    loaves: u32,
}

#[table]
pub struct Oven {
    owner: Ref<Baker>,
    heat: u32,
}

#[table]
pub struct Stall {
    host: Ref<Baker>,
    crowd: u32,
}

#[parameters]
struct Recipe {
    loaves: u32,
}

#[derive(Clone)]
struct Prices;

impl Numbers for Prices {
    type Number = f32;
}

#[derive(Clone)]
struct Debts;

impl Numbers for Debts {
    type Number = Ticks;
}

#[system(over = Baker)]
fn settle_debts(mut baker: BakerRow, prices: Res<Lookup<Prices>>, debts: Res<Lookup<Debts>>) {
    let row = baker.id().row();
    let owed = debts.get().at(row).extract(1usize);
    baker.set_loaves(u32::cast_from(prices.get().at(row) * 4.0) + owed);
}

#[bundle]
struct Kitchen {
    ovens: Ovens,
    owned: Partition<oven::owner>,
    recipe: Recipe,
}

#[cube]
impl Kitchen {
    fn output(&self, baker: u32) -> u32 {
        let mut heat = 0u32;
        for at in 0..self.owned.count(baker) {
            heat += self.ovens.at(self.owned.nth(baker, at)).heat();
        }
        heat * self.recipe.loaves
    }
}

#[parameters]
struct Weather {
    visitors: u32,
}

#[bundle]
struct Fair {
    stalls: Stalls,
    hosted: Partition<stall::host>,
    weather: Weather,
}

#[bundle]
struct Town {
    kitchen: Kitchen,
    fair: ComptimeOption<Fair>,
}

#[cube]
impl Town {
    fn baked(&self, baker: u32) -> u32 {
        let mut crowd = 0u32;
        #[comptime]
        match &self.fair {
            ComptimeOption::Some(fair) => {
                for at in 0..fair.hosted.count(baker) {
                    crowd += fair.stalls.at(fair.hosted.nth(baker, at)).crowd();
                }
                crowd *= fair.weather.visitors;
            }
            ComptimeOption::None => (),
        }
        self.kitchen.output(baker) + crowd
    }
}

#[system(over = Baker)]
fn bake(mut baker: BakerRow, town: Town) {
    let baked = town.baked(baker.id().row());
    baker.set_loaves(baked);
}

#[system(over = Baker)]
fn close_shop(mut baker: BakerRow, fair: ComptimeOption<Fair>) {
    let mut visitors = 1u32;
    #[comptime]
    match fair {
        ComptimeOption::Some(fair) => visitors = fair.weather.visitors,
        ComptimeOption::None => (),
    }
    baker.set_loaves(visitors);
}

#[system(over = Baker)]
fn count_stalls(mut baker: BakerRow, hosted: ComptimeOption<Partition<stall::host>>) {
    let row = baker.id().row();
    let count = #[comptime]
    match &hosted {
        ComptimeOption::Some(hosted) => hosted.count(row),
        ComptimeOption::None => 100,
    };
    baker.set_loaves(count);
}

#[derive(CubeType)]
struct Shelves {
    words: Words,
}

impl SystemParam for Shelves {
    const VIEW: View = View::Raw;

    fn tables() -> Vec<&'static str> {
        vec![Baker::NAME, Oven::NAME]
    }

    fn loose(scope: &dyn Fn(View) -> AccessScope) -> Vec<&'static str> {
        scope(Self::VIEW).loose(vec![Baker::NAME])
    }

    fn fetch(unit: &Unit<'_>) -> ShelvesExpand {
        ShelvesExpand {
            words: unit.arguments.read::<Words>(Baker::NAME).clone_unchecked(),
        }
    }
}

#[bundle]
struct Pantry {
    shelves: Shelves,
    kitchen: Kitchen,
}

#[system(over = Baker)]
fn restock(id: RowId, mut pantry: Pantry) {
    let baked = pantry.kitchen.output(id.row);
    pantry.shelves.words.set(id.row, baked);
}

#[system(over = Baker)]
fn stock(id: RowId, mut shelves: Shelves, town: Town) {
    shelves.words.set(id.row, town.baked(id.row));
}

#[system(over = Baker)]
fn inspect(id: RowId, shelves: Shelves, town: Town) {
    shelves.words.get(id.row + town.kitchen.ovens.count());
}

fn heat(oven: usize) -> u32 {
    (oven * 7 % 13) as u32
}

fn crowd(stall: usize) -> u32 {
    (stall * 100 + 1) as u32
}

fn ovens(device: &Device) -> TableStore {
    TableStore::filled::<Oven, OvenMirror, _>(device, 0..OVENS, |ovens, row, oven| {
        ovens.set_owner(row, (oven * 3 % BAKERS) as u32);
        ovens.set_heat(row, heat(oven));
    })
}

fn stalls(device: &Device) -> TableStore {
    TableStore::filled::<Stall, StallMirror, _>(device, 0..STALLS, |stalls, row, stall| {
        stalls.set_host(row, (stall * 2 % BAKERS) as u32);
        stalls.set_crowd(row, crowd(stall));
    })
}

fn town(device: &Device, tables: impl IntoIterator<Item = TableStore>) -> World {
    let mut world = World::holding(
        device,
        [TableStore::cleared::<Baker>(device, BAKERS)]
            .into_iter()
            .chain(tables),
    );
    world.tune(Recipe { loaves: 3 });
    world
}

fn baked(world: &World, system: impl System) -> Result<Vec<u32>> {
    world.play().run(system);
    let bakers = world.read::<Baker>()?;
    Ok((0..BAKERS).map(|baker| bakers.loaves(baker)).collect())
}

fn expected(stalls: usize) -> Vec<u32> {
    (0..BAKERS)
        .map(|baker| {
            let heat = (0..OVENS)
                .filter(|oven| oven * 3 % BAKERS == baker)
                .map(heat);
            let crowd = (0..stalls)
                .filter(|stall| stall * 2 % BAKERS == baker)
                .map(crowd);
            heat.sum::<u32>() * 3 + crowd.sum::<u32>() * 2
        })
        .collect()
}

#[test]
fn a_bundle_joins_tables_indexes_and_parameters_and_may_lack_a_part_on_gpu() -> Result<()> {
    let device = device(64)?;
    let quiet = town(&device, [ovens(&device)]);
    let mut busy = town(&device, [ovens(&device), stalls(&device)]);
    busy.tune(Weather { visitors: 2 });
    assert_eq!(baked(&quiet, bake)?, expected(0));
    assert_eq!(baked(&busy, bake)?, expected(STALLS));
    assert_eq!(baked(&quiet, stock)?, expected(0));
    assert_eq!(baked(&busy, stock)?, expected(STALLS));
    Ok(())
}

#[test]
fn an_index_of_a_table_the_world_lacks_is_an_absent_part_on_gpu() -> Result<()> {
    let device = device(64)?;
    let quiet = town(&device, []);
    let busy = town(&device, [stalls(&device)]);
    let hosted = (0..BAKERS as u32)
        .map(|baker| {
            (0..STALLS)
                .filter(|stall| (stall * 2 % BAKERS) as u32 == baker)
                .count() as u32
        })
        .collect::<Vec<_>>();
    assert_eq!(baked(&quiet, count_stalls)?, [100; BAKERS]);
    assert_eq!(baked(&busy, count_stalls)?, hosted);
    Ok(())
}

#[test]
fn a_schedule_takes_rules_with_parts_the_world_lacks_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .table::<Baker>()
        .rows::<Baker>(BAKERS)
        .schedule()
        .stage("close_shop", close_shop);
    let mut world = builder.build(device(64)?, 1)?;
    world.open()?;
    world.advance()?;
    let bakers = world.read::<Baker>()?;
    assert!((0..BAKERS).all(|baker| bakers.loaves(baker) == 1));
    Ok(())
}

#[test]
fn a_bundle_is_only_read_by_rules_that_write_other_tables_on_gpu() -> Result<()> {
    assert_eq!(bake.spec().scope, AccessScope::Listed);
    assert_eq!(inspect.spec().scope, AccessScope::Reads);
    assert_eq!(stock.spec().scope, AccessScope::Everything);
    assert_eq!(stock.spec().loose, [Baker::NAME]);
    let device = device(64)?;
    let world = town(&device, [ovens(&device)]);
    let owned = || world.index(Partition::<oven::owner>::id());
    let before = owned();
    world.play().run(stock).run(bake);
    assert!(Arc::ptr_eq(&before, &owned()));
    Ok(())
}

#[test]
fn a_raw_part_keeps_its_reach_inside_a_bundle() {
    let mutable = |view: View| view.scope(Grasp::Mutable);
    assert_eq!(Pantry::scope(&mutable), AccessScope::Everything);
    assert_eq!(Pantry::loose(&mutable), [Baker::NAME]);
    assert_eq!(Pantry::opened(), Kitchen::opened());
    assert_eq!(restock.spec().scope, AccessScope::Everything);
    assert!(restock.spec().loose.contains(&Baker::NAME));
}

#[test]
fn rules_look_numbers_up_by_position_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut world = town(&device, []);
    let prices = device.tensor(
        &(0..BAKERS)
            .map(|row| (row as f32 / 2.0).to_bits())
            .collect::<Vec<_>>(),
    );
    let debts = device.tensor(&(0..2 * BAKERS as u32).collect::<Vec<_>>());
    world
        .supply::<Lookup<Prices>>(move || Lookup::over(&prices))
        .supply::<Lookup<Debts>>(move || Lookup::over(&debts));
    assert_eq!(settle_debts.spec().scope, AccessScope::Listed);
    assert_eq!(baked(&world, settle_debts)?, [1, 5, 9, 13, 17]);
    Ok(())
}

#[test]
fn gathered_tables_share_one_buffer_and_keep_their_rows_on_gpu() -> Result<()> {
    let device = device(64)?;
    let apart = [
        ovens(&device),
        TableStore::vacant::<Baker>(&device),
        stalls(&device),
    ];
    let together = Store::gathered(&device, "Fairground", apart.clone());
    let [bakers, rest @ ..] = together.tables() else {
        panic!("a store keeps every table");
    };
    assert_eq!(rest.len(), 2);
    apart
        .iter()
        .zip(together.tables())
        .try_for_each(|(apart, together)| {
            assert!(bad_econ_compute::gpu::tensor::same_buffer(
                &bakers.buffer,
                &together.buffer
            ));
            assert_eq!(apart.schema.name, together.schema.name);
            assert_eq!(apart.download(&device)?, together.download(&device)?);
            Ok(())
        })
}
