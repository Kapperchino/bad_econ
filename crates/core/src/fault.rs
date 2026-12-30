pub use bad_econ_compute::system::{Fault, FaultId};

use crate::{
    gift::{AtomicWords, GiftOutOfRange},
    system::name_seed,
    table::{ColumnId, SeatsExhausted, Unlisted},
};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{ResourceTouch, Sharing, StandIn, StandIns, SystemParam, Unit, Writers, touch_fault},
};
use cubecl::prelude::*;
use std::{ops::Range, sync::Arc};

pub struct ArithmeticOverflow;
pub struct ArithmeticUnderflow;
pub struct DanglingReference;
pub struct DoubleClaim;
pub struct ColumnOutgrown;

impl Fault for ArithmeticOverflow {}
impl Fault for ArithmeticUnderflow {}
impl Fault for DanglingReference {}
impl Fault for DoubleClaim {}
impl Fault for ColumnOutgrown {}

pub fn column_mark(column: ColumnId) -> u32 {
    (name_seed(column.table).rotate_left(u32::BITS / 2) ^ name_seed(column.name)) | 1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Alias {
    fault: FaultId,
    recorded: FaultId,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FaultKinds {
    kinds: Arc<[FaultId]>,
    aliases: Arc<[Alias]>,
    base: u32,
    unlisted: Unlisted,
}

impl FaultKinds {
    fn assumed() -> Self {
        Self {
            unlisted: Unlisted::Assumed,
            ..Self::mapped(0, [])
        }
    }

    pub fn new(declared: impl IntoIterator<Item = FaultId>) -> Self {
        let mut kinds = [
            FaultId::of::<ArithmeticOverflow>(),
            FaultId::of::<ArithmeticUnderflow>(),
            FaultId::of::<DanglingReference>(),
            FaultId::of::<DoubleClaim>(),
            FaultId::of::<GiftOutOfRange>(),
            FaultId::of::<SeatsExhausted>(),
            FaultId::of::<ColumnOutgrown>(),
        ]
        .into_iter()
        .chain(declared)
        .collect::<Vec<_>>();
        kinds.sort_unstable();
        kinds.dedup();
        Self::mapped(0, kinds)
    }

    pub fn mapped(base: usize, kinds: impl IntoIterator<Item = FaultId>) -> Self {
        Self {
            kinds: kinds.into_iter().collect(),
            aliases: Arc::default(),
            base: base as u32,
            unlisted: Unlisted::Refused,
        }
    }

    pub fn recording(self, fault: FaultId, recorded: FaultId) -> Self {
        Self {
            aliases: self
                .aliases
                .iter()
                .copied()
                .chain([Alias { fault, recorded }])
                .collect(),
            ..self
        }
    }

    pub fn words(&self) -> usize {
        self.kinds.len() + 1
    }

    pub fn outgrown_word(&self) -> u32 {
        self.base + self.kinds.len() as u32
    }

    pub fn span(&self) -> Range<usize> {
        let base = self.base as usize;
        base..base + self.words()
    }

    fn recorded(&self, fault: FaultId) -> FaultId {
        self.aliases
            .iter()
            .find(|alias| alias.fault == fault)
            .map_or(fault, |alias| alias.recorded)
    }

    pub fn records(&self, fault: FaultId) -> bool {
        self.kinds.contains(&self.recorded(fault)) || self.unlisted == Unlisted::Assumed
    }

    fn kind(&self, fault: FaultId) -> u32 {
        let fault = self.recorded(fault);
        let listed = self.kinds.iter().position(|kind| *kind == fault);
        match (listed, self.unlisted) {
            (Some(kind), _) => kind as u32,
            (None, Unlisted::Assumed) => 0,
            (None, Unlisted::Refused) => panic!("{} was never declared", fault.name()),
        }
    }

    fn word(&self, fault: FaultId) -> u32 {
        self.base + self.kind(fault)
    }

    pub(crate) fn listed(&self) -> &[FaultId] {
        &self.kinds
    }

    pub fn raised(&self, words: &[u32]) -> Vec<FaultId> {
        self.kinds
            .iter()
            .zip(words.iter().skip(self.base as usize))
            .filter(|(_, word)| **word != 0)
            .map(|(kind, _)| *kind)
            .collect()
    }
}

const MARK_WORDS: usize = 3;

#[derive(CubeType, CubeLaunch)]
pub struct FaultAudit {
    marks: AtomicWords,
}

impl FaultAuditLaunch {
    pub fn marking(marks: <AtomicWords as LaunchArg>::RuntimeArg) -> Self {
        Self { marks }
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct Witness {
    marks: AtomicWords,
    row: u32,
    #[cube(comptime)]
    system: u32,
}

#[cube]
impl Witness {
    pub fn over(audit: &FaultAudit, row: u32, #[comptime] system: u32) -> Witness {
        Witness {
            marks: audit.marks.clone(),
            row,
            system,
        }
    }

    fn note(&self, #[comptime] kind: u32) {
        let at = comptime!(kind as usize * MARK_WORDS);
        self.marks[at].fetch_min(self.row);
        self.marks[at + 1].fetch_add(1u32);
        self.marks[at + 2].fetch_or(comptime!(self.system));
    }
}

impl Witness {
    fn called(unit: &Unit<'_>) -> ComptimeOptionExpand<Self> {
        match unit.arguments.find::<FaultAudit>("") {
            Some(audit) => ComptimeOptionExpand::Some(Self::__expand_over(
                unit.scope,
                &audit,
                unit.place().row,
                system_mark(unit.spec.name),
            )),
            None => ComptimeOptionExpand::None,
        }
    }
}

fn system_mark(name: &str) -> u32 {
    1 << (name_seed(name) % u32::BITS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FaultMark {
    pub first: u32,
    pub count: u32,
    systems: u32,
}

impl FaultMark {
    pub fn blank(kinds: &FaultKinds) -> Vec<u32> {
        [u32::MAX, 0, 0].repeat(kinds.kinds.len())
    }

    pub fn all(words: &[u32]) -> Vec<Option<Self>> {
        let (marks, _) = words.as_chunks::<MARK_WORDS>();
        marks
            .iter()
            .map(|&[first, count, systems]| {
                (count > 0).then_some(Self {
                    first,
                    count,
                    systems,
                })
            })
            .collect()
    }

    pub fn answered(words: &[u32]) -> bool {
        let (marks, _) = words.as_chunks::<MARK_WORDS>();
        marks.iter().all(|mark| *mark != [0; MARK_WORDS])
    }

    pub fn names(&self, system: &str) -> bool {
        self.systems & system_mark(system) != 0
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct Faults {
    words: Words,
    witness: ComptimeOption<Witness>,
    #[cube(comptime)]
    kinds: FaultKinds,
}

impl FaultsLaunch {
    pub fn bound(words: <Words as LaunchArg>::RuntimeArg, kinds: FaultKinds) -> Self {
        Self {
            words,
            witness: ComptimeOptionArgs::None,
            kinds,
        }
    }
}

#[cube]
fn note(witness: &ComptimeOption<Witness>, #[comptime] kind: u32) {
    #[comptime]
    match witness {
        ComptimeOption::Some(witness) => witness.note(kind),
        ComptimeOption::None => (),
    }
}

#[cube]
impl Faults {
    pub fn raise(&mut self, #[comptime] fault: FaultId, condition: bool) {
        comptime!(touch_fault(fault));
        if condition {
            self.words.set(
                comptime!(self.kinds.word(fault)),
                comptime!(1u32 << self.kinds.kind(fault)),
            );
            note(&self.witness, comptime!(self.kinds.kind(fault)));
        }
    }

    pub fn outgrow(&mut self, mark: u32, outgrown: bool) {
        let named = comptime!(self.kinds.outgrown_word());
        self.raise(comptime!(FaultId::of::<ColumnOutgrown>()), outgrown);
        if outgrown && self.words.get(named) == 0 {
            self.words.set(named, mark);
        }
    }
}

impl Faults {
    pub fn stand_in() -> StandIn {
        StandIn::new::<Self>(
            "",
            FaultsCompilationArg {
                words: Words::standing(),
                witness: ComptimeOptionCompilationArg::None,
                kinds: FaultKinds::assumed(),
            },
        )
    }

    pub fn of(unit: &Unit<'_>) -> FaultsExpand {
        FaultsExpand {
            witness: Witness::called(unit),
            ..unit.arguments.read::<Faults>("").clone()
        }
    }
}

impl SystemParam for Faults {
    fn stand_ins() -> StandIns {
        StandIns::Known(vec![Self::stand_in()])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Self::of(unit)
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct ClaimAudit {
    marks: AtomicWords,
    previous: u32,
    threads: u32,
    parts: u32,
}

impl ClaimAuditLaunch {
    pub fn reserved(
        marks: <AtomicWords as LaunchArg>::RuntimeArg,
        previous: u32,
        writers: Writers,
    ) -> Self {
        Self {
            marks,
            previous,
            threads: writers.threads as u32,
            parts: writers.parts as u32,
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Claims {
    marks: AtomicWords,
    previous: u32,
    owner: u32,
}

#[cube]
impl Claims {
    pub fn new(audit: &ClaimAudit, thread: u32, part: u32) -> Claims {
        let valid = thread < audit.threads && part < audit.parts;
        let owner = audit.previous + part * audit.threads + thread + 1;
        Claims {
            marks: audit.marks.clone(),
            previous: audit.previous,
            owner: select(valid, owner, 0u32),
        }
    }

    pub fn admit(&self, at: u32, faults: &mut Faults) -> bool {
        let mut admitted = false;
        if at < self.marks.len() as u32 {
            let mut held = self.marks[at as usize].load();
            while held <= self.previous && self.owner != 0 {
                self.marks[at as usize].compare_exchange_weak(held, self.owner);
                held = self.marks[at as usize].load();
            }
            admitted = held == self.owner && self.owner != 0;
        }
        faults.raise(comptime!(FaultId::of::<DoubleClaim>()), !admitted);
        admitted
    }
}

impl Claims {
    pub fn audited(unit: &Unit<'_>) -> ComptimeOptionExpand<Self> {
        let place = unit.place();
        match unit.arguments.find::<ClaimAudit>("") {
            Some(audit) => ComptimeOptionExpand::Some(Self::__expand_new(
                unit.scope,
                &audit,
                place.thread,
                place.part,
            )),
            None => ComptimeOptionExpand::None,
        }
    }
}

#[derive(CubeType)]
pub struct FaultWords {
    pub words: Box<[u32]>,
}

impl FaultWords {
    pub fn touched(sharing: Sharing) -> ResourceTouch {
        ResourceTouch::standing("fault_words", sharing)
    }
}

impl SystemParam for FaultWords {
    fn resources() -> Vec<ResourceTouch> {
        vec![Self::touched(Sharing::Commute)]
    }

    fn stand_ins() -> StandIns {
        StandIns::awaited(vec![Faults::stand_in()])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let faults = unit.arguments.read::<Faults>("");
        FaultWordsExpand {
            words: faults.words.__expand_slice_method(unit.scope),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        parameters,
        play::Play,
        system,
        system::{Group, RowId},
        table,
        table::{At, ColumnMarker, Key, KeyCount, Ref},
        world::{TableStore, World},
    };
    use anyhow::Result;
    use bad_econ_compute::{
        system::{Members, Program},
        testing::device,
    };
    use cubecl::prelude::*;

    const SEATS: usize = 200;

    #[table]
    pub struct Seat {
        taken: u32,
        #[run(Arm, 2)]
        left: u32,
        right: u32,
    }

    pub struct Side;

    impl Key for Side {
        const COUNT: KeyCount = KeyCount::Fixed(2);
    }

    #[table]
    pub struct Stool {
        sides: Indexed<Side, u32>,
        top: u32,
    }

    #[system(over = Stool, per = Side)]
    #[partitioned(stool, side)]
    fn separate_keys(mut stool: StoolRow, side: At<Side>) {
        stool.set_sides(side, side.index() + 1);
    }

    #[system(over = Stool, per = Side)]
    fn same_key(mut stool: StoolRow) {
        stool.set_sides(At::<Side>::new(0u32), 3u32);
    }

    type OtherRow = StoolRow;

    #[system(over = Stool, per = Side)]
    #[partitioned(stool, side)]
    fn hidden_alias(mut stool: StoolRow, side: At<Side>, mut other: OtherRow) {
        stool.set_sides(side, 1u32);
        other.set_sides(At::<Side>::new(0u32), 2u32);
    }

    #[system(over = Stool, lanes = Plane)]
    fn same_row(mut stool: StoolRow, group: Group) {
        stool.set_top(group.lane());
    }

    #[system(over = Stool)]
    fn whole_rows(id: RowId, stools: Stools) {
        let mut stool = stools.claim_row(Ref::<Stool>::new(id.row / 2));
        stool.set_top(id.row);
        stool.set_sides(At::<Side>::new(1u32), id.row);
    }

    #[system(over = Stool)]
    fn mixed_rows(id: RowId, stools: Stools) {
        let row = Ref::<Stool>::new(id.row / 2);
        if id.row % 2 == 0 {
            stools.claim_row(row).set_top(id.row);
        } else {
            stools
                .claim_at(row)
                .set_sides(At::<Side>::new(0u32), id.row);
        }
    }

    #[test]
    fn keys_lanes_and_whole_rows_respect_their_ownership_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Stool>(&device, SEATS)]);
        assert_eq!(
            world.instance(separate_keys).spec.claimed_writes().count(),
            0
        );
        assert_eq!(world.instance(same_key).spec.claimed_writes().count(), 1);
        assert_eq!(world.instance(same_row).spec.claimed_writes().count(), 1);
        assert_eq!(world.instance(whole_rows).spec.whole_rows, ["Stool"]);
        assert!(world.instance(mixed_rows).spec.whole_rows.is_empty());
        world.play().run(separate_keys).run(mixed_rows);
        world.check()?;
        let stools = world.read::<Stool>()?;
        for row in 0..SEATS / 2 {
            assert_eq!(stools.top(row), 2 * row as u32);
            assert_eq!(stools.sides(row, 0), 2 * row as u32 + 1);
            assert_eq!(stools.sides(row, 1), 2);
        }
        let check = || {
            assert_eq!(
                world.check().unwrap_err().to_string(),
                "day 0 raised DoubleClaim"
            );
            world.clear_faults();
        };
        world.play().run(same_key);
        check();
        world.play().run(same_row);
        check();
        world.play().run(hidden_alias);
        check();
        world.play().run(whole_rows);
        check();
        Ok(())
    }

    #[parameters]
    struct Shift {
        by: u32,
    }

    #[system(over = Seat)]
    fn pass_seats(id: RowId, seats: Seats, shift: Shift) {
        let target = (id.row + shift.by) % seats.count();
        let mut seat = seats.claim_at(Ref::<Seat>::new(target));
        seat.set_taken(id.row);
        seat.set_taken(id.row + 1);
    }

    #[system(over = Seat)]
    fn crowd_one_seat(id: RowId, seats: Seats) {
        let mut seat = seats.claim_at(Ref::<Seat>::new(0u32));
        seat.set_taken(id.row + 1);
    }

    #[system(over = Seat)]
    fn crowd_one_arm(id: RowId, seats: Seats) {
        let mut seat = seats.claim_at(Ref::<Seat>::new(id.row / 2));
        seat.set_arm(At::<Arm>::new(0u32), id.row + 1);
    }

    #[system(over = Seat)]
    fn take_separate_arms(id: RowId, seats: Seats) {
        let mut seat = seats.claim_at(Ref::<Seat>::new(id.row / 2));
        seat.set_arm(At::<Arm>::new(id.row % 2), id.row + 1);
    }

    #[system(over = Seat)]
    fn pick_arms(seat: SeatRow, seats: Seats) {
        let row = seat.id().row();
        let mut spot = seat
            .pick(seat::taken::ID, 0u32)
            .or(row % 2 == 0, &seat.pick(seat::left::ID, 0u32));
        spot.set::<u32>(row + 1);
        if row % 2 == 0 {
            seats.claim_at(Ref::<Seat>::new(row + 1)).set_left(row + 2);
        }
    }

    #[test]
    fn picked_fields_use_only_their_own_marks_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, SEATS)]);
        world.play().run(pick_arms);
        world.check()?;
        let seats = world.read::<Seat>()?;
        for row in 0..SEATS {
            assert_eq!(seats.left(row), row as u32 + 1);
            assert_eq!(seats.taken(row), (row % 2 * (row + 1)) as u32);
        }
        Ok(())
    }

    #[test]
    fn compact_marks_distinguish_arms_and_survive_changes_in_write_sets_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, SEATS)]);
        Play::new(&world).tune(Shift { by: 0 }).run(pass_seats);
        Play::new(&world).run(take_separate_arms);
        Play::new(&world).tune(Shift { by: 1 }).run(pass_seats);
        world.check()?;
        let seats = world.read::<Seat>()?;
        for row in 0..SEATS / 2 {
            assert_eq!(seats.left(row), (2 * row + 1) as u32);
            assert_eq!(seats.right(row), (2 * row + 2) as u32);
            assert_eq!(seats.taken(row + 1), row as u32 + 1);
        }
        Ok(())
    }

    #[system(over = Seat)]
    fn past_last_seat(id: RowId, seats: Seats) {
        let mut seat = seats.claim_at(Ref::<Seat>::new(seats.count() + id.row));
        seat.set_taken(9u32);
    }

    #[system(over = Seat)]
    fn occupy_next(mut seat: SeatRow, seats: Seats) {
        let next = (seat.id().row() + 1) % seats.count();
        seat.set_taken(1u32);
        seats.claim_at(Ref::<Seat>::new(next)).set_taken(2u32);
    }

    #[test]
    fn a_claim_cannot_collide_with_a_direct_write_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, SEATS)]);
        Play::new(&world).run(occupy_next);
        assert_eq!(
            world.check().unwrap_err().to_string(),
            "day 0 raised DoubleClaim"
        );
        Ok(())
    }

    const PART_OFFSET: usize = 1 << 20;

    #[system(threads)]
    #[access(writes(Seat::taken))]
    fn overlap_parts(seats: Seats, members: Members) {
        let target = select(members.part == 0, comptime!(PART_OFFSET as u32), 0u32);
        if members.item == target {
            seats
                .claim_at(Ref::<Seat>::new(0u32))
                .set_taken(members.part + 1);
        }
    }

    #[test]
    fn a_million_threads_cannot_alias_the_next_partition_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, 1)]);
        Program::over(&device, 2)
            .items(overlap_parts, |part| [PART_OFFSET + 1, 1][part])
            .build()
            .run(&world, &[]);
        assert_eq!(
            world.check().unwrap_err().to_string(),
            "day 0 raised DoubleClaim"
        );
        Ok(())
    }

    #[test]
    fn out_of_range_claims_leave_neighbouring_columns_untouched_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, SEATS)]);
        Play::new(&world).run(past_last_seat);
        assert_eq!(
            world.check().unwrap_err().to_string(),
            "day 0 raised DanglingReference"
        );
        let seats = world.read::<Seat>()?;
        for row in 0..SEATS {
            assert_eq!(seats.taken(row), 0);
            assert_eq!(seats.left(row), 0);
            assert_eq!(seats.right(row), 0);
        }
        Ok(())
    }

    #[test]
    fn a_cell_claimed_by_two_threads_in_one_launch_faults_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, SEATS)]);
        let shifts = 300u32;
        (0..shifts).for_each(|by| {
            Play::new(&world).tune(Shift { by }).run(pass_seats);
        });
        world.check()?;
        let seats = world.read::<Seat>()?;
        let last = shifts as usize - 1;
        (0..SEATS).for_each(|row| {
            assert_eq!(
                seats.taken((row + last) % SEATS),
                row as u32 + 1,
                "row {row}"
            );
        });
        Play::new(&world).run(crowd_one_seat);
        assert_eq!(
            world.check().unwrap_err().to_string(),
            "day 0 raised DoubleClaim"
        );
        Ok(())
    }

    #[test]
    fn a_run_cell_claimed_by_two_threads_in_one_launch_faults_on_gpu() -> Result<()> {
        let device = device(64)?;
        let world = World::holding(&device, [TableStore::cleared::<Seat>(&device, SEATS)]);
        Play::new(&world).run(crowd_one_arm);
        assert_eq!(
            world.check().unwrap_err().to_string(),
            "day 0 raised DoubleClaim"
        );
        Ok(())
    }
}
