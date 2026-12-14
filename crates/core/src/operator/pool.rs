use super::{ladder::want, room::Room};
use crate::{
    stream::{FieldSpan, StreamStore},
    system,
};
use bad_econ_compute::{
    Device,
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{equal, native, ticks, zero},
    },
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const PRECISE: u64 = 1 << 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unspent {
    Kept,
    PassedOn,
}

pub struct Pool<'a> {
    pub shares: &'a CubeTensor,
    pub floors: &'a CubeTensor,
    pub buyers: usize,
    pub room: &'a Room,
    pub reserves: &'a CubeTensor,
    pub gates: &'a CubeTensor,
    pub tiers: &'a [u32],
    pub unspent: Unspent,
}

pub(super) struct Contribution<'a> {
    pub wants: &'a StreamStore,
    pub stand: usize,
    pub service: Service,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Service {
    Open,
    Closed,
}

#[derive(CubeType, CubeLaunch)]
struct ChangeInput {
    wants: Words,
    rows: u32,
    change: Words,
    seeking: Words,
    left: Words,
    first: u32,
    #[cube(comptime)]
    service: Service,
}

#[cube]
impl ChangeInput {
    fn owner(&self, row: u32) -> u32 {
        self.wants
            .get(comptime!(FieldSpan::of::<want::owner>().start) * self.rows + row)
    }
}

#[cube]
fn field_at(rows: u32, row: u32, #[comptime] field: FieldSpan) -> u32 {
    comptime!(field.start) * rows + row * comptime!(TICK_WORDS as u32)
}

#[system(threads)]
fn return_change(input: Config<ChangeInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let at = input.first + input.owner(row);
        let budget = input.wants.amount(field_at(
            input.rows,
            row,
            comptime!(FieldSpan::of::<want::budget>()),
        ));
        let wanted = input.wants.amount(field_at(
            input.rows,
            row,
            comptime!(FieldSpan::of::<want::amount>()),
        ));
        let seeks = comptime!(input.service == Service::Open) && !equal(wanted, zero());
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
fn refill(input: Config<ChangeInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let at = input.first + input.owner(row);
        let budget = input.change.amount(at * comptime!(TICK_WORDS as u32));
        input.wants.set_amount(
            field_at(input.rows, row, comptime!(FieldSpan::of::<want::budget>())),
            budget,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct SplitInput {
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
        self.change.set_amount(
            at * comptime!(TICK_WORDS as u32),
            ticks(u32::cast_from(amount), u32::cast_from(amount >> 32u64)),
        );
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

    fn past(&self, first: u32) -> u32 {
        let mut past = first + 1;
        while past < self.stands && self.tiers.get(past) == self.tiers.get(first) {
            past += 1;
        }
        past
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
            let at = stand * self.buyers + buyer;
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
        holdings
    }

    fn split(&mut self, buyer: u32, first: u32, past: u32, purse: u64, cash: u64) -> u64 {
        let shares = self.holdings(buyer, first, past).shares;
        let shift = select(purse > comptime!(PRECISE), 20u64, 0u64);
        let mut given = 0u64;
        for stand in first..past {
            let at = stand * self.buyers + buyer;
            let part = ((purse >> shift) * self.share(at) / max(shares, 1u64)) << shift;
            let granted = min(part, self.allowed(at, cash));
            self.set_change(at, granted);
            given += granted;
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
                let past = input.past(first);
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
            let kept = all.keeper * input.buyers + buyer;
            let change = input.change(kept) + carried;
            input.set_change(kept, change);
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
        stands: usize,
        opened: usize,
        contributions: &[Contribution<'_>],
    ) {
        let cells = stands * self.buyers;
        let [change, seeking, left] = [cells * TICK_WORDS, cells, cells].map(|words| {
            let cleared = device.empty(words);
            device.clear(&cleared);
            cleared
        });
        let launch = |contribution: &Contribution<'_>| ChangeInputLaunch {
            wants: contribution.wants.records().buffer_arg(),
            rows: contribution.wants.capacity as u32,
            change: change.buffer_arg(),
            seeking: seeking.buffer_arg(),
            left: left.buffer_arg(),
            first: (contribution.stand * self.buyers) as u32,
            service: contribution.service,
        };
        let each = |rows| Tiling::whole(ITEMS, rows, device.workgroup());
        contributions.iter().for_each(|contribution| {
            dispatch::<_, ChangeInput>(
                device,
                return_change,
                each(contribution.wants.capacity),
                |_| launch(contribution),
            );
        });
        dispatch::<_, SplitInput>(device, split_again, each(self.buyers), |_| {
            SplitInputLaunch {
                change: change.buffer_arg(),
                seeking: seeking.buffer_arg(),
                left: left.buffer_arg(),
                shares: self.shares.buffer_arg(),
                floors: self.floors.buffer_arg(),
                reserves: self.reserves.buffer_arg(),
                gates: self.gates.buffer_arg(),
                tiers: device.tensor(self.tiers).buffer_arg(),
                buyers: self.buyers as u32,
                stands: opened as u32,
            }
        });
        contributions.iter().for_each(|contribution| {
            dispatch::<_, ChangeInput>(device, refill, each(contribution.wants.capacity), |_| {
                launch(contribution)
            });
        });
    }
}
