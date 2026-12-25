use super::{
    climb::wide,
    ladder::{SLOTS, want},
    room::{Room, tier_end},
};
use crate::{
    record,
    stream::{Counts, FieldSpan, Part, Parts},
    system,
};
use bad_econ_compute::{
    Device,
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{equal, native, quotient, zero},
    },
    system::{AsBufferArg, Binding, Config, Members, Program, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const PRECISE: u64 = 1 << 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unspent {
    Kept,
    PassedOn,
}

pub struct Purse<'a> {
    pub cells: &'a CubeTensor,
    pub stride: usize,
    pub buyers: usize,
    pub count: usize,
}

pub struct Pool<'a> {
    pub purse: Purse<'a>,
    pub shares: &'a CubeTensor,
    pub floors: &'a CubeTensor,
    pub room: &'a Room,
    pub reserves: &'a CubeTensor,
    pub gates: &'a CubeTensor,
    pub tiers: &'a [u32],
    pub unspent: Unspent,
}

#[record]
pub struct Contribution {
    wants: u32,
    rows: u32,
    stand: u32,
    seeks: u32,
    counted: u32,
    stocked: u32,
    classes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Service {
    Open,
    Closed,
}

#[derive(CubeType, CubeLaunch)]
struct CellInput {
    words: Words,
    stride: u32,
}

#[cube]
impl CellInput {
    fn held(&self, stand: u32, buyer: u32) -> u32 {
        self.words.get(stand * self.stride + buyer)
    }

    fn at(&self, stand: u32, buyer: u32) -> u32 {
        max(self.held(stand, buyer), 1) - 1
    }
}

#[derive(CubeType, CubeLaunch)]
struct ChangeInput {
    cells: CellInput,
    wants: Words,
    change: Words,
    seeking: Words,
    left: Words,
    wanted: Words,
    stocked: Words,
}

#[derive(Clone, Copy)]
pub(super) struct Census<'a> {
    pub wanted: &'a CubeTensor,
    pub stocked: &'a CubeTensor,
}

#[cube]
impl ChangeInput {
    fn contributes(&self, part: &Contribution, row: u32) -> bool {
        row < self.wanted.get(part.counted)
    }

    fn served(&self, part: &Contribution) -> bool {
        let mut sellers = 0u32;
        for class in 0..part.classes {
            sellers += self
                .stocked
                .get(part.stocked + class * comptime!(Counts::width(SLOTS) as u32));
        }
        part.seeks != 0 && sellers > 0
    }

    fn cell(&self, part: &Contribution, row: u32) -> u32 {
        let owner = comptime!(FieldSpan::of::<want::owner>().start) * part.rows + row;
        self.cells
            .at(part.stand, self.wants.get(part.wants + owner))
    }
}

#[cube]
fn field_at(part: &Contribution, row: u32, #[comptime] field: FieldSpan) -> u32 {
    part.wants + comptime!(field.start) * part.rows + row * comptime!(TICK_WORDS as u32)
}

#[system(threads)]
fn return_change(input: Config<ChangeInput>, part: Part<Contribution>, members: Members) {
    let mut input = input.value;
    let part = part.value;
    let row = members.item;
    if input.contributes(&part, row) {
        let at = input.cell(&part, row);
        let budget = input.wants.amount(field_at(
            &part,
            row,
            comptime!(FieldSpan::of::<want::budget>()),
        ));
        let wanted = input.wants.amount(field_at(
            &part,
            row,
            comptime!(FieldSpan::of::<want::amount>()),
        ));
        let seeks = input.served(&part) && !equal(wanted, zero());
        input
            .change
            .set_amount(at * comptime!(TICK_WORDS as u32), budget);
        input.seeking.set(at, u32::cast_from(seeks));
        input.left.set(
            at,
            u32::cast_from(min(native(wanted), comptime!(u64::from(u32::MAX)))),
        );
    }
}

#[system(threads)]
fn refill(input: Config<ChangeInput>, part: Part<Contribution>, members: Members) {
    let mut input = input.value;
    let part = part.value;
    let row = members.item;
    if input.contributes(&part, row) {
        let budget = input
            .change
            .amount(input.cell(&part, row) * comptime!(TICK_WORDS as u32));
        input.wants.set_amount(
            field_at(&part, row, comptime!(FieldSpan::of::<want::budget>())),
            budget,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct SplitInput {
    cells: CellInput,
    change: Words,
    seeking: Words,
    left: Words,
    shares: Words,
    floors: Words,
    reserves: Words,
    gates: Words,
    tiers: Words,
    buyers: u32,
    stands: u32,
}

#[derive(CubeType)]
struct Holdings {
    cash: u64,
    shares: u64,
    reserve: u64,
    keeper: u32,
    short: bool,
}

#[cube]
impl SplitInput {
    fn change(&self, at: u32) -> u64 {
        native(self.change.amount(at * comptime!(TICK_WORDS as u32)))
    }

    fn set_change(&mut self, at: u32, amount: u64) {
        self.change
            .set_amount(at * comptime!(TICK_WORDS as u32), wide(amount));
    }

    fn share(&self, at: u32) -> u64 {
        select(
            self.seeking.get(at) != 0,
            max(u64::cast_from(self.shares.get(at)), 1u64),
            0u64,
        )
    }

    fn allowed(&self, at: u32, cash: u64) -> u64 {
        let floor = native(self.floors.amount(at * comptime!(TICK_WORDS as u32)));
        cash - min(cash, floor)
    }

    fn holdings(&self, buyer: u32, first: u32, past: u32) -> Holdings {
        let mut holdings = Holdings {
            cash: 0u64,
            shares: 0u64,
            reserve: 0u64,
            keeper: past,
            short: false,
        };
        for stand in first..past {
            if self.cells.held(stand, buyer) != 0 {
                self.count(&mut holdings, stand, self.cells.at(stand, buyer));
            }
        }
        holdings
    }

    fn count(&self, holdings: &mut Holdings, stand: u32, at: u32) {
        let change = self.change(at);
        let share = self.share(at);
        holdings.cash += change;
        holdings.shares += share;
        holdings.reserve += select(
            share > 0u64,
            native(self.reserves.amount(at * comptime!(TICK_WORDS as u32))),
            0u64,
        );
        holdings.short = holdings.short || self.left.get(at) > self.gates.get(at);
        if change + share > 0u64 {
            holdings.keeper = min(holdings.keeper, stand);
        }
    }

    fn split(&mut self, buyer: u32, first: u32, past: u32, purse: u64, cash: u64) -> u64 {
        let shares = self.holdings(buyer, first, past).shares;
        let shift = select(purse > comptime!(PRECISE), 20u64, 0u64);
        let mut given = 0u64;
        for stand in first..past {
            if self.cells.held(stand, buyer) != 0 {
                let at = self.cells.at(stand, buyer);
                let part = quotient((purse >> shift) * self.share(at), max(shares, 1u64)) << shift;
                let granted = min(part, self.allowed(at, cash));
                self.set_change(at, granted);
                given += granted;
            }
        }
        purse - given
    }
}

#[system(threads)]
fn split_again(input: Config<SplitInput>, members: Members) {
    let mut input = input.value;
    let buyer = members.item;
    if buyer < input.buyers {
        let stands = input.stands;
        let all = input.holdings(buyer, 0u32, stands);
        if all.shares > 0u64 {
            let mut carried = 0u64;
            let mut first = 0u32;
            let mut short = false;
            while first < stands {
                let past = tier_end(&input.tiers, first, stands);
                if !short {
                    let tier = input.holdings(buyer, first, past);
                    let purse = carried + tier.cash;
                    let passes = past < stands && !tier.short;
                    let kept = select(passes, min(purse, tier.reserve), purse);
                    carried = purse - kept + input.split(buyer, first, past, kept, all.cash);
                    short = tier.short;
                }
                first = past;
            }
            let kept = input.cells.at(all.keeper, buyer);
            let change = input.change(kept) + carried;
            input.set_change(kept, change);
        }
    }
}

impl Purse<'_> {
    fn cells(&self) -> CellInputLaunch {
        CellInputLaunch {
            words: self.cells.buffer_arg(),
            stride: self.stride as u32,
        }
    }
}

impl Pool<'_> {
    pub fn turns(&self) -> usize {
        self.tiers.last().map_or(1, |&last| last as usize + 1)
    }

    pub fn opened(&self, turns: usize) -> usize {
        self.tiers.partition_point(|&tier| (tier as usize) < turns)
    }

    pub(super) fn share_again(
        &self,
        device: &Device,
        opened: usize,
        wants: &CubeTensor,
        census: Census<'_>,
        contributions: &[ContributionHost],
    ) {
        let cells = self.purse.count;
        let [change, seeking, left] = [cells * TICK_WORDS, cells, cells].map(|words| {
            let cleared = device.empty(words);
            device.clear(&cleared);
            cleared
        });
        let parts = Parts::<Contribution>::new(device, contributions);
        let supplies = [
            parts.binding(),
            Binding::of::<ChangeInput>(|| ChangeInputLaunch {
                cells: self.purse.cells(),
                wants: wants.buffer_arg(),
                change: change.buffer_arg(),
                seeking: seeking.buffer_arg(),
                left: left.buffer_arg(),
                wanted: census.wanted.buffer_arg(),
                stocked: census.stocked.buffer_arg(),
            }),
        ];
        let rows = |part: usize| contributions[part].rows as usize;
        Program::over(device, contributions.len())
            .items(return_change, rows)
            .build()
            .run(device, &supplies);
        dispatch(device, split_again, Tiling::items(self.purse.buyers), {
            SplitInputLaunch {
                cells: self.purse.cells(),
                change: change.buffer_arg(),
                seeking: seeking.buffer_arg(),
                left: left.buffer_arg(),
                shares: self.shares.buffer_arg(),
                floors: self.floors.buffer_arg(),
                reserves: self.reserves.buffer_arg(),
                gates: self.gates.buffer_arg(),
                tiers: device.tensor(self.tiers).buffer_arg(),
                buyers: self.purse.buyers as u32,
                stands: opened as u32,
            }
        });
        Program::over(device, contributions.len())
            .items(refill, rows)
            .build()
            .run(device, &supplies);
    }
}
