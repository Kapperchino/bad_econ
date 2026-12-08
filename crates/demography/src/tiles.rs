use super::kernels::{OccupationalExposure, probability_draw};
use super::{
    DemographyParameters, DemographyPolicy, HouseholdRange, LIVING, NO_WORKER, PERSON_DRAWS,
    PersonLayout as P,
};
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::parallel::{Reduction, ScanMode, reduce};
use bad_econ_compute::system::{DRAW, HOUSEHOLD, PEOPLE, RANGE_WORD, TABLE, WORD};
use bad_econ_compute::{
    Device,
    storage::{
        codes::{Code, good_column},
        layout::{LOW_WORD, TICK_WORDS},
        tiles::{Row, Words, coordinates},
        words::*,
    },
    system::{Members, Partitioning},
};
use bad_econ_domain::{Field, Good, GoodAccount, codes::StateCode};
use bad_econ_economy::state::{ReadLedger, ReadLedgerExpand, read_ledger};
use cubecl::prelude::*;
use cubecl::tile::Tile;

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct PersonRecord {
    tile: Tile,
    base: u32,
}

#[cube]
impl PersonRecord {
    fn words(&self) -> Words {
        Words::of(&self.tile, PEOPLE)
    }

    pub fn number(&self, #[comptime] field: usize) -> u32 {
        self.words().get(self.base + comptime!(field as u32))
    }

    pub fn amount(&self, #[comptime] field: usize) -> Ticks {
        self.words().amount(self.base + comptime!(field as u32))
    }

    pub fn set_number(&mut self, #[comptime] field: usize, value: u32) {
        let mut words = self.words();
        words.set(self.base + comptime!(field as u32), value);
    }

    pub fn copy_from(&mut self, source: &PersonRecord) {
        let mut words = self.words();
        let origin = source.words();
        #[unroll]
        for word in 0..P::WORDS {
            words.set(
                self.base + comptime!(word as u32),
                origin.get(source.base + comptime!(word as u32)),
            );
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct People {
    tile: Tile,
}

#[cube]
impl People {
    pub fn of(tile: &Tile) -> People {
        People { tile: tile.clone() }
    }

    pub fn at(&self, person: u32) -> PersonRecord {
        PersonRecord {
            tile: self.tile.clone(),
            base: person * comptime!(P::WORDS as u32),
        }
    }

    pub fn identity(&self, person: u32) -> Ticks {
        self.at(person).amount(P::IDENTITY)
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct MemberSpan {
    pub start: u32,
    pub count: u32,
}

#[cube]
impl MemberSpan {
    pub fn of(range: &Row) -> MemberSpan {
        MemberSpan {
            start: range.number(HouseholdRange::START),
            count: range.number(HouseholdRange::COUNT),
        }
    }

    pub fn holds(&self, person: u32) -> bool {
        self.count > 0 && person >= self.start && person - self.start < self.count
    }

    pub fn find(&self, people: &People, identity: Ticks) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = self.start + offset;
            worker = select(equal(people.identity(person), identity), person, worker);
        }
        worker
    }

    pub fn first_eligible(&self, people: &People, parameters: &DemographyParameters) -> u32 {
        let mut worker = u32::new(comptime!(i64::from(NO_WORKER)));
        for offset in 0..self.count {
            let person = people.at(self.start + offset);
            let age = person.number(P::AGE);
            let eligible = parameters.is_working_age(age) && person.number(P::CAUSE) == LIVING;
            worker = select(eligible && worker == NO_WORKER, self.start + offset, worker);
        }
        worker
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct RangeTable {
    tile: Tile,
}

#[cube]
impl RangeTable {
    pub fn of(tile: &Tile) -> RangeTable {
        RangeTable { tile: tile.clone() }
    }

    fn field(&self, household: u32, #[comptime] field: usize) -> u32 {
        self.tile.values().read::<u32>(
            comptime!(vec![HOUSEHOLD, RANGE_WORD]),
            &coordinates(household, comptime!(field as u32)),
        )
    }

    pub fn start(&self, household: u32) -> u32 {
        self.field(household, HouseholdRange::START)
    }

    pub fn count(&self, household: u32) -> u32 {
        self.field(household, HouseholdRange::COUNT)
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct Births {
    tile: Tile,
}

#[cube]
impl Births {
    pub fn of(tile: &Tile) -> Births {
        Births { tile: tile.clone() }
    }

    pub fn get(&self, household: u32) -> u32 {
        Words::of(&self.tile, HOUSEHOLD).get(household)
    }

    pub fn set(&mut self, household: u32, value: u32) {
        let mut words = Words::of(&self.tile, HOUSEHOLD);
        words.set(household, value);
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct Samples {
    tile: Tile,
}

#[cube]
impl Samples {
    pub fn of(tile: &Tile) -> Samples {
        Samples { tile: tile.clone() }
    }

    pub fn value(&self, index: u32) -> f32 {
        f32::reinterpret(Words::of(&self.tile, DRAW).get(index))
    }

    pub fn person(&self, person: u32, #[comptime] draw: usize) -> f32 {
        self.value(person * comptime!(PERSON_DRAWS as u32) + comptime!(draw as u32))
    }

    pub fn draw(&self, person: u32, #[comptime] draw: usize) -> Ticks {
        probability_draw(
            self.person(person, draw),
            self.person(person, comptime!(draw + 1)),
        )
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct PolicyTables {
    pub parameters: DemographyParameters,
    food: Tile,
    background: Tile,
    occupational: Tile,
    vulnerability: Tile,
    cold_vulnerability: Tile,
}

#[cube]
fn table_entry(table: &Tile, index: u32) -> u32 {
    Words::of(table, TABLE).get(index)
}

#[cube]
impl PolicyTables {
    pub fn of(policy: &DemographyPolicy, space: &Partitioning) -> PolicyTables {
        PolicyTables {
            parameters: policy.parameters.clone(),
            food: policy.food.tile(space),
            background: policy.background.tile(space),
            occupational: policy.occupational.tile(space),
            vulnerability: policy.vulnerability.tile(space),
            cold_vulnerability: policy.cold_vulnerability.tile(space),
        }
    }

    pub fn food(&self, band: u32) -> u32 {
        table_entry(&self.food, band)
    }

    pub fn background(&self, band: u32) -> u32 {
        table_entry(&self.background, band)
    }

    pub fn occupational(&self, good: u32) -> u32 {
        table_entry(&self.occupational, good)
    }

    pub fn occupational_good(&self, #[comptime] good: Good) -> u32 {
        table_entry(&self.occupational, comptime!(good.index() as u32))
    }

    pub fn vulnerability(&self, band: u32) -> u32 {
        table_entry(&self.vulnerability, band)
    }

    pub fn cold_vulnerability(&self, band: u32) -> u32 {
        table_entry(&self.cold_vulnerability, band)
    }

    pub(super) fn household_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue).risk(
            self.occupational_good(Good::Grain),
            self.parameters.reference_minutes,
        )
    }

    pub(super) fn cartage_risk(&self, minutes: u32, fatigue: u32) -> Ticks {
        OccupationalExposure::unprotected(minutes, fatigue).risk(
            self.occupational_good(Good::Railway),
            self.parameters.reference_minutes,
        )
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub(super) struct StateTiles {
    tile: Tile,
    stride: u32,
}

#[cube]
impl StateTiles {
    pub fn of(tile: &Tile, stride: u32) -> StateTiles {
        StateTiles {
            tile: tile.clone(),
            stride,
        }
    }

    fn word(&self, field: u32, actor: u32) -> u32 {
        (field * self.stride + actor) * comptime!(TICK_WORDS as u32)
    }

    pub fn set_number(&mut self, #[comptime] field: Field, actor: u32, value: u32) {
        let mut words = Words::of(&self.tile, WORD);
        words.set_amount(self.word(comptime!(field as u32), actor), ticks(value, 0));
    }
}

read_ledger!(
    StateTiles,
    [],
    fn value_at(&self, field: u32, actor: u32) -> Ticks {
        Words::of(&self.tile, WORD).amount(self.word(field, actor))
    }
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PartialLanes {
    Plane,
    Workgroup,
}

impl PartialLanes {
    pub fn new(device: &Device) -> Self {
        match (ScanMode::new(device), device.capabilities.plane_width()) {
            (ScanMode::Plane, PlaneWidth::Fixed(32)) => Self::Plane,
            _ => Self::Workgroup,
        }
    }

    pub fn partials(self, device: &Device, rows: usize) -> usize {
        rows.div_ceil(match self {
            Self::Plane => 32,
            Self::Workgroup => device.workgroup() as usize,
        })
    }
}

#[derive(CubeType, Clone)]
pub(super) struct PartialRow {
    pub index: u32,
    pub leader: bool,
}

#[cube]
impl PartialRow {
    pub fn of(row: u32, members: &Members, #[comptime] lanes: PartialLanes) -> PartialRow {
        let width = match comptime!(lanes) {
            PartialLanes::Plane => 32u32,
            PartialLanes::Workgroup => members.width,
        };
        PartialRow {
            index: row / width,
            leader: members.unit.is_multiple_of(width),
        }
    }
}

#[cube]
pub(super) fn lane_sum(value: u32, members: &Members, #[comptime] lanes: PartialLanes) -> u32 {
    match comptime!(lanes) {
        PartialLanes::Plane => plane_sum(value),
        PartialLanes::Workgroup => {
            let total = reduce::<u32>(value, comptime!(Reduction::Sum), members);
            sync_cube();
            total
        }
    }
}

#[cube]
pub(super) fn lane_sum_wide(value: u64, members: &Members, #[comptime] lanes: PartialLanes) -> u64 {
    let low = lane_sum(u32::cast_from(value) & 0xffff, members, lanes);
    let middle = lane_sum(u32::cast_from(value) >> 16, members, lanes);
    let high = lane_sum(u32::cast_from(value >> 32), members, lanes);
    u64::cast_from(low) + (u64::cast_from(middle) << 16) + (u64::cast_from(high) << 32)
}
