use crate::{
    system,
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{Column, ColumnId, ColumnLoad, ColumnMarker, ColumnSpan, Ref, Spot, SpotExpand, Vec3},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    parallel::group::{Grouped, GroupedOrder, KeyGroups, key_bits},
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Members, Survey, SurveyKind, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::{
    frontend::branch::{for_expand, if_expand},
    prelude::*,
    unexpanded,
};
use std::marker::PhantomData;

const LEAST_BUCKETS: usize = 64;
const ROW_STEP: u32 = 0x9e37_79b1;
const LAYER_STEP: u32 = 0x85eb_ca77;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Tile {
    x: i32,
    y: i32,
    z: i32,
}

#[cube]
impl Tile {
    fn of(place: Vec3, scale: f32) -> Tile {
        Tile {
            x: i32::cast_from((place.x * scale).floor()),
            y: i32::cast_from((place.y * scale).floor()),
            z: i32::cast_from((place.z * scale).floor()),
        }
    }

    fn bucket(self, buckets: u32) -> u32 {
        let mixed = u32::reinterpret(self.x)
            + u32::reinterpret(self.y) * comptime!(ROW_STEP)
            + u32::reinterpret(self.z) * comptime!(LAYER_STEP);
        mixed & (buckets - 1)
    }

    #[allow(dead_code)]
    fn matches(self, other: Tile) -> bool {
        self.x == other.x && self.y == other.y && self.z == other.z
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight(f32);

impl Sight {
    pub const fn new(reach: f32) -> Self {
        assert!(
            reach > 0.0 && reach.is_finite(),
            "a sight reaches a positive distance"
        );
        Self(reach)
    }
}

#[diagnostic::on_unimplemented(
    message = "rows cannot be found by their distance along `{Self}`",
    label = "this column has no sight",
    note = "put #[sight(2.0)] on the column, with the distance rows usually look"
)]
pub trait Sighted: ColumnMarker {
    const SIGHT: Sight;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NearPass {
    Keys,
    Spots,
}

#[derive(CubeType, CubeLaunch)]
struct SettleInput {
    table: Words,
    order: Words,
    keys: Words,
    ranges: Words,
    spots: Words,
    base: u32,
    stride: u32,
    rows: u32,
    items: u32,
    region: u32,
    buckets: u32,
    scale: f32,
    #[cube(comptime)]
    span: ColumnSpan,
    #[cube(comptime)]
    pass: NearPass,
}

#[cube]
impl SettleInput {
    fn word(&self, row: u32, #[comptime] axis: u32) -> u32 {
        self.table.get(
            self.base
                + comptime!(self.span.start) * self.stride
                + row * comptime!(self.span.words)
                + comptime!(axis),
        )
    }

    fn place(&self, row: u32) -> Vec3 {
        let mut z = 0.0f32;
        if comptime!(self.span.words == 3) {
            z = f32::reinterpret(self.word(row, 2u32));
        }
        Vec3 {
            x: f32::reinterpret(self.word(row, 0u32)),
            y: f32::reinterpret(self.word(row, 1u32)),
            z,
        }
    }

    fn fill_key(&mut self, row: u32) {
        let bucket = Tile::of(self.place(row), self.scale).bucket(self.buckets);
        self.keys
            .set(row, select(row < self.rows, bucket + 1, 0u32));
    }

    fn fill_spot(&mut self, position: u32) {
        let grouped = Grouped::new(self.items, self.region);
        if position < grouped.count(&self.order) {
            let key = grouped.key(&self.order, position);
            if grouped.first(&self.order, position) {
                self.ranges.set(key, position);
            }
            if grouped.last(&self.order, position) {
                self.ranges.set(self.buckets + key, position + 1);
            }
            let row = grouped.item(&self.order, position);
            #[unroll]
            for axis in 0..comptime!(self.span.words) {
                self.spots.set(
                    position * comptime!(self.span.words) + axis,
                    self.word(row, axis),
                );
            }
        }
    }
}

#[system(threads)]
fn settle_spots(input: Config<SettleInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item < input.items {
        match comptime!(input.pass) {
            NearPass::Keys => input.fill_key(item),
            NearPass::Spots => input.fill_spot(item),
        }
    }
}

pub struct NearStore {
    order: CubeTensor,
    ranges: CubeTensor,
    spots: CubeTensor,
    sorted: GroupedOrder,
    buckets: usize,
    scale: f32,
}

impl NearStore {
    pub fn build(device: &Device, table: &TableStore, column: ColumnId) -> Self {
        let span = table.layout.span(column);
        let sight = table
            .schema
            .column(column)
            .and_then(|column| column.sight)
            .unwrap_or_else(|| panic!("{}::{} has no sight", column.table, column.name));
        let items = table.rows.max(1);
        let buckets = items.next_power_of_two().max(LEAST_BUCKETS);
        let groups = KeyGroups::new(device, items);
        let ranges = device.empty(2 * buckets);
        device.clear(&ranges);
        let spots = device.empty(items * span.words as usize);
        let scale = sight.0.recip();
        let launch = |pass, region| {
            dispatch(
                device,
                settle_spots,
                Tiling::items(items),
                SettleInputLaunch {
                    table: table.buffer.buffer_arg(),
                    order: groups.buffer.buffer_arg(),
                    keys: groups.keys.buffer_arg(),
                    ranges: ranges.buffer_arg(),
                    spots: spots.buffer_arg(),
                    base: table.base as u32,
                    stride: table.stride as u32,
                    rows: table.rows as u32,
                    items: items as u32,
                    region,
                    buckets: buckets as u32,
                    scale,
                    span,
                    pass,
                },
            );
        };
        launch(NearPass::Keys, 0);
        let sorted = groups.sort(device, key_bits(buckets - 1));
        launch(NearPass::Spots, sorted.region);
        Self {
            order: groups.buffer,
            ranges,
            spots,
            sorted,
            buckets,
            scale,
        }
    }

    pub fn argument(&self, survey: Survey) -> BoundArgument {
        BoundArgument::new::<NearInput>(
            &survey.label(),
            NearInputLaunch {
                order: self.order.buffer_arg(),
                ranges: self.ranges.buffer_arg(),
                spots: self.spots.buffer_arg(),
                items: self.sorted.items,
                region: self.sorted.region,
                buckets: self.buckets as u32,
                scale: self.scale,
            },
        )
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
#[allow(dead_code)]
pub struct NearInput {
    order: Words,
    ranges: Words,
    spots: Words,
    items: u32,
    region: u32,
    buckets: u32,
    scale: f32,
}

#[cube]
impl NearInput {
    pub fn settled(&self, position: u32) -> u32 {
        Grouped::new(self.items, self.region).item(&self.order, position)
    }
}

#[derive(CubeType)]
pub struct Near<C: 'static> {
    input: NearInput,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> Near<C>
where
    C::Value: Spot,
{
    #[allow(dead_code)]
    fn over(input: &NearInput) -> Near<C> {
        Near::<C> {
            input: input.clone(),
            column: comptime!(PhantomData),
        }
    }

    pub fn within(&self, here: C::Value, reach: f32) -> Around<C> {
        Around::<C> {
            input: self.input.clone(),
            here,
            reach,
            passed: u32::MAX,
        }
    }
}

impl<C: ColumnMarker> Near<C> {
    const SURVEY: Survey = Survey {
        column: C::ID,
        kind: SurveyKind::Nearby,
    };
}

impl<C: Sighted> SystemParam for Near<C>
where
    C::Value: Spot,
{
    fn surveys() -> Vec<Survey> {
        vec![Self::SURVEY]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<NearInput>(
            &Self::SURVEY.label(),
            NearInputCompilationArg {
                order: Words::standing(),
                ranges: Words::standing(),
                spots: Words::standing(),
                items: Default::default(),
                region: Default::default(),
                buckets: Default::default(),
                scale: Default::default(),
            },
        )])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Near::<C>::__expand_over(
            unit.scope,
            &unit.arguments.read::<NearInput>(&Self::SURVEY.label()),
        )
    }
}

#[derive(CubeType)]
pub struct Neighbour<C: ColumnMarker> {
    pub id: Ref<C::Table>,
    pub offset: C::Value,
    pub distance_squared: f32,
}

#[cube]
impl<C: ColumnMarker> Neighbour<C> {
    pub fn distance(&self) -> f32 {
        self.distance_squared.sqrt()
    }
}

#[derive(CubeType)]
#[allow(dead_code)]
struct Candidate<C: ColumnMarker> {
    neighbour: Neighbour<C>,
    present: bool,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
#[allow(dead_code)]
struct Lot {
    start: u32,
    end: u32,
}

#[derive(CubeType)]
#[allow(dead_code)]
pub struct Around<C: ColumnMarker> {
    input: NearInput,
    here: C::Value,
    reach: f32,
    passed: u32,
}

#[cube]
impl<C: ColumnMarker> Around<C>
where
    C::Value: Spot,
{
    pub fn except(self, id: Ref<C::Table>) -> Around<C> {
        Around::<C> {
            input: self.input,
            here: self.here,
            reach: self.reach,
            passed: id.row(),
        }
    }

    #[allow(dead_code)]
    fn corner(&self, step: f32) -> Tile {
        let here = self.here.lifted();
        Tile::of(
            Vec3 {
                x: here.x + step,
                y: here.y + step,
                z: here.z + step,
            },
            self.input.scale,
        )
    }

    #[allow(dead_code)]
    fn lowest(&self) -> Tile {
        self.corner(-self.reach)
    }

    #[allow(dead_code)]
    fn highest(&self) -> Tile {
        self.corner(self.reach)
    }

    #[allow(dead_code)]
    fn lot(&self, tile: Tile) -> Lot {
        let bucket = tile.bucket(self.input.buckets);
        Lot {
            start: self.input.ranges.get(bucket),
            end: self.input.ranges.get(self.input.buckets + bucket),
        }
    }

    #[allow(dead_code)]
    fn candidate(&self, tile: Tile, at: u32) -> Candidate<C> {
        let spot = C::Value::load(
            &self.input.spots,
            at * comptime!(<C::Value as Column>::WORDS as u32),
        );
        let offset = C::Value::between(&self.here, &spot);
        let distance_squared = offset.lifted().length_squared();
        let grouped = Grouped::new(self.input.items, self.input.region);
        let row = grouped.item(&self.input.order, at);
        let settled = Tile::of(spot.lifted(), self.input.scale);
        Candidate::<C> {
            neighbour: Neighbour::<C> {
                id: Ref::<C::Table>::new(row),
                offset,
                distance_squared,
            },
            present: distance_squared <= self.reach * self.reach
                && settled.matches(tile)
                && row != self.passed,
        }
    }
}

impl<C: ColumnMarker> IntoIterator for Around<C> {
    type Item = Neighbour<C>;
    type IntoIter = std::vec::IntoIter<Neighbour<C>>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

#[cube]
fn past_last(last: i32) -> i32 {
    last + 1
}

fn each(
    scope: &Scope,
    first: NativeExpand<i32>,
    last: NativeExpand<i32>,
    body: impl FnMut(&Scope, NativeExpand<i32>),
) {
    let end = past_last::expand(scope, last);
    for_expand(scope, RangeExpand::new(first, end), false, body);
}

impl<C: ColumnMarker> Iterable for AroundExpand<C>
where
    C::Value: Spot,
{
    type Item = NeighbourExpand<C>;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        let first = self.__expand_lowest_method(scope);
        let last = self.__expand_highest_method(scope);
        each(scope, first.z, last.z, |scope, z| {
            each(scope, first.y, last.y, |scope, y| {
                each(scope, first.x, last.x, |scope, x| {
                    let tile = TileExpand { x, y, z };
                    let lot = self.__expand_lot_method(scope, tile);
                    let places = RangeExpand::new(lot.start, lot.end);
                    for_expand(scope, places, false, |scope, at| {
                        let candidate = self.__expand_candidate_method(scope, tile, at);
                        if_expand(scope, candidate.present, false, |scope| {
                            body(scope, candidate.neighbour);
                        });
                    });
                });
            });
        });
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(scope, body);
    }
}
