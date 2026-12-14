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

pub struct Pool<'a> {
    pub shares: &'a CubeTensor,
    pub buyers: usize,
    pub room: &'a Room,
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
    shares: Words,
    buyers: u32,
    stands: u32,
}

#[cube]
impl SplitInput {
    fn change(&self, at: u32) -> u64 {
        native(self.change.amount(at * comptime!(TICK_WORDS as u32)))
    }

    fn share(&self, at: u32) -> u64 {
        select(
            self.seeking.get(at) != 0,
            max(u64::cast_from(self.shares.get(at)), 1u64),
            0u64,
        )
    }
}

#[system(threads)]
fn split_again(input: Config<SplitInput>, members: Members) {
    let mut input = input.value;
    let buyer = members.item;
    if buyer < input.buyers {
        let mut purse = 0u64;
        let mut shares = 0u64;
        for stand in 0..input.stands {
            let at = stand * input.buyers + buyer;
            purse += input.change(at);
            shares += input.share(at);
        }
        let shift = select(purse > comptime!(PRECISE), 20u64, 0u64);
        for stand in 0..input.stands {
            let at = stand * input.buyers + buyer;
            let part = select(
                shares == 0u64,
                input.change(at),
                ((purse >> shift) * input.share(at) / max(shares, 1u64)) << shift,
            );
            input.change.set_amount(
                at * comptime!(TICK_WORDS as u32),
                ticks(u32::cast_from(part), u32::cast_from(part >> 32u64)),
            );
        }
    }
}

impl Pool<'_> {
    pub(super) fn share_again(
        &self,
        device: &Device,
        stands: usize,
        contributions: &[Contribution<'_>],
    ) {
        let cells = stands * self.buyers;
        let [change, seeking] = [cells * TICK_WORDS, cells].map(|words| {
            let cleared = device.empty(words);
            device.clear(&cleared);
            cleared
        });
        let launch = |contribution: &Contribution<'_>| ChangeInputLaunch {
            wants: contribution.wants.records().buffer_arg(),
            rows: contribution.wants.capacity as u32,
            change: change.buffer_arg(),
            seeking: seeking.buffer_arg(),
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
                shares: self.shares.buffer_arg(),
                buyers: self.buyers as u32,
                stands: stands as u32,
            }
        });
        contributions.iter().for_each(|contribution| {
            dispatch::<_, ChangeInput>(device, refill, each(contribution.wants.capacity), |_| {
                launch(contribution)
            });
        });
    }
}
