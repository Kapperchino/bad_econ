use super::tile::{Tile, before_tile, prefix_tile, reduce_tile};
use super::{Members, StandIns, SystemParam, Unit};
use crate::{
    Device,
    capabilities::{PlaneOps, PlaneWidth, SIMDGROUP_WIDTH},
    parallel::{
        Reduction,
        crew::Chunk,
        prefix_sum, reduce,
        reduction::Folded,
        search::{Candidates, CandidatesExpand},
        workgroup::WorkgroupTree,
    },
    storage::{
        flags::{FaultFlags, KernelFaults},
        layout::{HIGH_WORD, LOW_WORD},
        words::{CheckedTicks, Ticks, narrowed, native, ticks},
    },
};
use bad_econ_compute::kernel::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaneMode {
    Tile(Tile),
    Plane,
    Shared,
    Single,
}

impl LaneMode {
    pub fn of(device: &Device) -> Self {
        let capabilities = device.capabilities;
        match (capabilities.plane_ops, capabilities.plane_width()) {
            (PlaneOps::Supported, PlaneWidth::Fixed(SIMDGROUP_WIDTH)) => Self::Plane,
            _ => Self::Shared,
        }
    }
}

const PIECE_BITS: u32 = u32::BITS - SIMDGROUP_WIDTH.ilog2();
const PIECES: u32 = u64::BITS.div_ceil(PIECE_BITS);
const _: () = assert!(PIECES == 3);

#[device_fn]
fn piece_of(amount: u64, #[comptime] piece: u32) -> u32 {
    let mask = comptime!((1u64 << PIECE_BITS) - 1);
    u32::cast_from((amount >> comptime!((piece * PIECE_BITS) as u64)) & mask)
}

#[device_fn]
fn restored(sum: u32, #[comptime] piece: u32) -> u64 {
    u64::cast_from(sum) << comptime!((piece * PIECE_BITS) as u64)
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Winner {
    pub key: u32,
    pub id: u32,
    pub own: bool,
}

#[derive(KernelType, Clone)]
#[expand(derive(Clone))]
pub struct Group {
    members: Members,
    #[fixed]
    mode: LaneMode,
}

#[derive(KernelType)]
pub struct LaneReader {
    group: Group,
    index: u32,
}

#[device_fn]
impl LaneReader {
    pub fn read<T: Numeric>(&self, value: T) -> T {
        match comptime!(self.group.mode) {
            LaneMode::Single => value,
            LaneMode::Tile(_) | LaneMode::Plane => plane_shuffle(value, self.index),
            LaneMode::Shared => {
                let values = WorkgroupTree::lanes::<T>(value, &self.group.members);
                sync_group();
                let result = values[self.index as usize];
                sync_group();
                result
            }
        }
    }

    pub fn wide(&self, value: u64) -> u64 {
        let low = self.read::<u32>(value as u32);
        let high = self.read::<u32>((value >> 32u64) as u32);
        native(ticks(low, high))
    }
}

#[device_fn]
impl Group {
    pub fn over(members: Members, #[comptime] mode: LaneMode) -> Group {
        Group { members, mode }
    }

    pub fn alone() -> Group {
        Group {
            members: Members {
                unit: 0u32,
                width: 1u32,
                item: 0u32,
                group: 0u32,
                part: 0u32,
            },
            mode: LaneMode::Single,
        }
    }

    pub fn lane(&self) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => 0u32,
            LaneMode::Tile(_) | LaneMode::Plane | LaneMode::Shared => self.members.unit,
        }
    }

    pub fn width(&self) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => 1u32,
            LaneMode::Tile(_) | LaneMode::Plane | LaneMode::Shared => self.members.width,
        }
    }

    pub fn leader(&self) -> bool {
        self.lane() == 0
    }

    pub fn reader(&self, lane: u32) -> LaneReader {
        let at = min(lane, self.width() - 1u32);
        let index = match comptime!(self.mode) {
            LaneMode::Single | LaneMode::Shared | LaneMode::Plane => at,
            LaneMode::Tile(tile) => (UNIT_POS_PLANE & comptime!(!(tile.width() - 1))) + at,
        };
        LaneReader {
            group: self.clone(),
            index,
        }
    }

    pub fn read_lane<T: Numeric>(&self, value: T, lane: u32) -> T {
        self.reader(lane).read::<T>(value)
    }

    pub fn read_wide(&self, value: u64, lane: u32) -> u64 {
        self.reader(lane).wide(value)
    }

    pub fn min_loss(&self, loss: f32, rank: u32) -> u32 {
        let key = select(
            loss >= 0.0f32 && loss < f32::MAX,
            u32::reinterpret(loss),
            u32::MAX,
        );
        self.min_by(key, rank).id
    }

    pub fn sum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Tile(tile) => reduce_tile(value, tile, comptime!(Reduction::Sum)),
            LaneMode::Plane => plane_sum(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Sum), &self.members),
        }
    }

    pub fn minimum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Tile(tile) => reduce_tile(value, tile, comptime!(Reduction::Minimum)),
            LaneMode::Plane => plane_min(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Minimum), &self.members),
        }
    }

    pub fn maximum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Tile(tile) => reduce_tile(value, tile, comptime!(Reduction::Maximum)),
            LaneMode::Plane => plane_max(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Maximum), &self.members),
        }
    }

    pub fn count(&self, present: bool) -> u32 {
        self.sum(u32::cast_from(present))
    }

    pub fn prefix(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Tile(tile) => prefix_tile(value, self.lane(), tile),
            LaneMode::Plane => plane_inclusive_sum(value),
            LaneMode::Shared => prefix_sum::<u32>(value, &self.members).inclusive,
        }
    }

    pub fn least(&self, amount: Ticks) -> Ticks {
        let high = amount.extract(HIGH_WORD);
        let least_high = self.minimum(high);
        let low = select(high == least_high, amount.extract(LOW_WORD), u32::MAX);
        ticks(self.minimum(low), least_high)
    }

    pub fn min_by(&self, key: u32, id: u32) -> Winner {
        self.winner(self.minimum(key), key, id)
    }

    pub fn max_by(&self, key: u32, id: u32) -> Winner {
        self.winner(self.maximum(key), key, id)
    }

    pub fn total(&self, amount: Ticks) -> CheckedTicks {
        self.checked_total(native(amount))
    }

    pub fn folded(&self, lane: &Folded) -> CheckedTicks {
        match comptime!(self.mode) {
            LaneMode::Single => lane.checked(),
            LaneMode::Tile(_) | LaneMode::Plane => lane.in_plane(self),
            LaneMode::Shared => lane.across(&self.members),
        }
    }

    pub fn checked_total(&self, amount: u64) -> CheckedTicks {
        match comptime!(self.mode) {
            LaneMode::Single => CheckedTicks {
                value: narrowed(amount),
                faults: KernelFaults::none(),
            },
            LaneMode::Shared => {
                let low = self.sum64(amount & 0xffff_ffffu64);
                let high = self.sum64(amount >> 32u64) + (low >> 32u64);
                CheckedTicks {
                    value: ticks(low as u32, high as u32),
                    faults: KernelFaults::when(
                        high > 0xffff_ffffu64,
                        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
                    ),
                }
            }
            LaneMode::Tile(_) | LaneMode::Plane => {
                let low = self.sum(piece_of(amount, comptime!(0u32)));
                let middle = self.sum(piece_of(amount, comptime!(1u32)));
                let high = self.sum(piece_of(amount, comptime!(2u32)));
                let lower = restored(low, comptime!(0u32)) + restored(middle, comptime!(1u32));
                let room =
                    (comptime!(u64::MAX).runtime() - lower) >> comptime!((2 * PIECE_BITS) as u64);
                CheckedTicks {
                    value: narrowed(lower + restored(high, comptime!(2u32))),
                    faults: KernelFaults::when(
                        u64::cast_from(high) > room,
                        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
                    ),
                }
            }
        }
    }

    pub fn checked_sum64(&self, amount: u64, control: &mut [u32]) -> u64 {
        native(self.checked_total(amount).record(control))
    }

    pub fn sum64(&self, amount: u64) -> u64 {
        match comptime!(self.mode) {
            LaneMode::Single => amount,
            LaneMode::Tile(_) | LaneMode::Plane => {
                let mut total = 0u64;
                #[unroll]
                for piece in 0..comptime!(PIECES) {
                    total += restored(self.sum(piece_of(amount, piece)), piece);
                }
                total
            }
            LaneMode::Shared => reduce::<u64>(amount, comptime!(Reduction::Sum), &self.members),
        }
    }

    pub fn capped_before(&self, amount: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => 0u32,
            LaneMode::Tile(tile) => before_tile(amount, self.lane(), tile),
            LaneMode::Plane | LaneMode::Shared => {
                min(self.before64(amount as u64), comptime!(u32::MAX as u64)) as u32
            }
        }
    }

    pub fn before64(&self, amount: u64) -> u64 {
        match comptime!(self.mode) {
            LaneMode::Single => 0u64,
            LaneMode::Tile(_) => {
                let mut through = 0u64;
                #[unroll]
                for piece in 0..comptime!(PIECES) {
                    through += restored(self.prefix(piece_of(amount, piece)), piece);
                }
                through - amount
            }
            LaneMode::Plane => {
                let mut before = 0u64;
                #[unroll]
                for piece in 0..comptime!(PIECES) {
                    before += restored(plane_exclusive_sum(piece_of(amount, piece)), piece);
                }
                before
            }
            LaneMode::Shared => prefix_sum::<u64>(amount, &self.members).inclusive - amount,
        }
    }

    pub fn settle(&self) {
        sync_storage();
    }

    fn seek<C: Candidates>(&self, choices: &C, start: u32) -> u32 {
        let mut next = start;
        if self.width() == 1 {
            next = choices.next(start);
        }
        next
    }

    pub fn first<C: Candidates>(&self, choices: &C) -> u32 {
        self.seek::<C>(choices, self.lane())
    }

    pub fn following<C: Candidates>(&self, choices: &C, current: u32) -> u32 {
        let remaining = comptime!(u32::MAX).runtime() - current;
        self.seek::<C>(choices, current + min(self.width(), remaining))
    }

    pub fn includes<C: Candidates>(&self, choices: &C, current: u32) -> bool {
        if self.width() == 1 {
            true
        } else {
            choices.next(current) == current
        }
    }

    pub fn block(&self, count: u32) -> Chunk {
        Chunk::partition(count, self.lane(), self.width())
    }

    pub fn owns(&self, index: u32) -> bool {
        index % self.width() == self.lane()
    }

    pub fn local_index(&self, index: u32) -> u32 {
        index / self.width()
    }

    pub fn global_index(&self, local: u32) -> u32 {
        self.lane() + local * self.width()
    }

    pub fn rounds(&self, start: u32, end: u32) -> Rounds {
        Rounds {
            start,
            end,
            offset: self.lane(),
            stride: self.width(),
        }
    }

    pub fn split(&self, start: u32, end: u32) -> Split {
        Split {
            first: start + self.lane(),
            end,
            stride: self.width(),
        }
    }

    fn winner(&self, best: u32, key: u32, id: u32) -> Winner {
        let winner = self.minimum(select(key == best, id, u32::MAX));
        Winner {
            key: best,
            id: winner,
            own: key == best && id == winner,
        }
    }
}

#[derive(KernelType)]
#[allow(dead_code)]
pub struct Split {
    first: u32,
    end: u32,
    stride: u32,
}

impl IntoIterator for Split {
    type Item = u32;
    type IntoIter = std::vec::IntoIter<u32>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

impl Iterable for SplitExpand {
    type Item = NativeExpand<u32>;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        range_stepped::expand(scope, self.first, self.end, self.stride).expand(scope, body);
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(scope, body);
    }
}

#[derive(KernelType)]
pub struct Round {
    pub index: u32,
    pub active: bool,
}

#[derive(KernelType)]
#[allow(dead_code)]
pub struct Rounds {
    start: u32,
    end: u32,
    offset: u32,
    stride: u32,
}

#[device_fn]
impl Rounds {
    pub fn at(&self, first: u32) -> Round {
        Round {
            index: first + self.offset,
            active: self.offset < self.end - first,
        }
    }
}

impl IntoIterator for Rounds {
    type Item = Round;
    type IntoIter = std::vec::IntoIter<Round>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

impl Iterable for RoundsExpand {
    type Item = RoundExpand;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        range_stepped::expand(scope, self.start, self.end, self.stride)
            .expand(scope, &mut |scope, first| {
                body(scope, self.__expand_at_method(scope, first))
            });
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(scope, body);
    }
}

impl SystemParam for Group {
    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Group::__expand_over(unit.scope, Members::fetch(unit), unit.lane_mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        storage::{layout::decode, tiles::Words},
        system,
        system::{AsBufferArg, Config, Tiling, dispatch},
        testing::device,
    };
    use anyhow::Result;

    #[derive(KernelType, KernelArgs)]
    struct ScanInput {
        values: Words,
        before: Words,
        through: Words,
        totals: Words,
        faults: Words,
        #[fixed]
        mode: LaneMode,
    }

    #[system(threads)]
    fn scan_lanes(input: Config<ScanInput>, members: Members) {
        let mut input = input.value;
        let row = members.item;
        let mut local = members;
        if let LaneMode::Tile(tile) = comptime!(input.mode) {
            local.width = comptime!(tile.width()).runtime();
            local.unit = row % local.width;
        }
        let group = Group::over(local, comptime!(input.mode));
        let amount = input.values.wide(2 * row);
        input
            .before
            .set_amount(2 * row, narrowed(group.before64(amount)));
        input.through.set(row, group.prefix(u32::cast_from(amount)));
        let checked = group.checked_total(amount);
        input.totals.set_amount(2 * row, checked.value);
        input.faults.set(row, checked.faults.bits());
    }

    #[test]
    fn lane_prefixes_carry_across_pieces_and_restart_at_group_boundaries_on_gpu() -> Result<()> {
        let device = device(64)?;
        let width = SIMDGROUP_WIDTH as usize;
        let amounts = [
            0,
            1,
            (1 << 27) - 1,
            1 << 27,
            1 << 32,
            (1 << 54) - 1,
            1 << 54,
            u64::MAX,
        ];
        let values = amounts
            .into_iter()
            .cycle()
            .take(width)
            .chain(std::iter::repeat_n(u64::MAX, width))
            .chain(0..u64::from(SIMDGROUP_WIDTH))
            .collect::<Vec<_>>();
        let words = values
            .iter()
            .flat_map(|&n| [n as u32, (n >> 32) as u32])
            .collect::<Vec<_>>();
        let source = device.tensor(&words);
        let mut modes = vec![LaneMode::Shared, LaneMode::of(&device)];
        if device.capabilities.platform == crate::capabilities::Platform::MetalSimdgroups {
            modes.extend([Tile::Pair, Tile::Quad, Tile::Eight, Tile::Sixteen].map(LaneMode::Tile));
        }
        for mode in modes {
            let width = match mode {
                LaneMode::Tile(tile) => tile.width() as usize,
                _ => width,
            };
            let before = device.empty(words.len());
            let through = device.empty(values.len());
            let totals = device.empty(words.len());
            let faults = device.empty(values.len());
            dispatch(
                &device,
                scan_lanes,
                Tiling::whole(values.len(), SIMDGROUP_WIDTH),
                ScanInputLaunch {
                    values: source.buffer_arg(),
                    before: before.buffer_arg(),
                    through: through.buffer_arg(),
                    totals: totals.buffer_arg(),
                    faults: faults.buffer_arg(),
                    mode,
                },
            );
            let before = decode(&device.read(&before)?);
            let through = device.read(&through)?;
            let totals = decode(&device.read(&totals)?);
            let faults = device.read(&faults)?;
            for (group, block) in values.chunks_exact(width).enumerate() {
                let expected = block.iter().copied().map(u128::from).sum::<u128>();
                let overflow = u32::from(expected > u128::from(u64::MAX));
                let mut sum = 0u64;
                for (lane, &amount) in block.iter().enumerate() {
                    let row = group * width + lane;
                    assert_eq!(totals[row], expected as u64, "{mode:?} row {row}");
                    assert_eq!(
                        faults[row],
                        overflow * FaultFlags::ARITHMETIC_OVERFLOW.bits(),
                        "{mode:?} row {row}"
                    );
                    assert_eq!(before[row], sum, "{mode:?} row {row}");
                    sum = sum.wrapping_add(amount);
                    assert_eq!(through[row], sum as u32, "{mode:?} row {row}");
                }
            }
        }
        Ok(())
    }
}
