use super::{
    interface::{Matching, OperatorRun},
    prefix::{prefix_words, tick_prefix},
    segments::{SegmentBuffers, Segments},
    terms::Trade,
};
use crate::{
    Ticks,
    stream::{Counts, FieldSpan, Record, RecordLoad, StreamStore},
    system,
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{equal, lt, minimum, minus, plus, ticks, zero},
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Side {
    pub group: FieldSpan,
    pub quantity: FieldSpan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Terms {
    Any,
    WithinLimit { limit: FieldSpan, price: FieldSpan },
}

#[derive(Clone, Copy, Debug)]
pub struct Clearing {
    pub claims: Side,
    pub offers: Side,
    pub terms: Terms,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum LineEnd {
    Start,
    Finish,
}

#[derive(CubeType)]
struct LineProbe {
    side: Segments,
    group: u32,
    point: Ticks,
    #[cube(comptime)]
    end: LineEnd,
}

#[cube]
impl SortedProbe for LineProbe {
    fn precedes(&self, index: u32) -> bool {
        let group = self.side.target(index);
        let within = match comptime!(self.end) {
            LineEnd::Start => lt(self.side.before(index), self.point),
            LineEnd::Finish => !lt(self.point, self.side.through(index)),
        };
        group < self.group || (group == self.group && within)
    }
}

#[cube]
fn rows_before(side: &Segments, group: u32, point: Ticks, #[comptime] end: LineEnd) -> u32 {
    let probe = LineProbe {
        side: side.clone(),
        group,
        point,
        end,
    };
    partition_point::<LineProbe>(&probe, 0u32, side.count())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ClearingPass {
    Claims,
    Offers,
    ClaimsLeft,
    OffersLeft,
}

#[derive(CubeType, CubeLaunch)]
struct ClearingInput {
    claims: Segments,
    offers: Segments,
    claim_slots: Words,
    offer_slots: Words,
    flags: Words,
    trades: Words,
    served: Words,
    claims_left: Words,
    offers_left: Words,
    capacity: u32,
    #[cube(comptime)]
    terms: Terms,
    #[cube(comptime)]
    pass: ClearingPass,
}

#[cube]
impl ClearingInput {
    fn agrees(&self, claim: u32, offer: u32) -> bool {
        match comptime!(self.terms) {
            Terms::Any => true,
            Terms::WithinLimit { limit, price } => {
                self.offers.word(offer, price) <= self.claims.word(claim, limit)
            }
        }
    }

    fn settle(&mut self, slot: u32, claim: u32, offer: u32, from: Ticks) {
        let until = minimum(self.claims.through(claim), self.offers.through(offer));
        let amount = minus(until, from);
        if self.agrees(claim, offer) && !equal(amount, zero()) {
            self.flags.set(slot, 1u32);
            self.served
                .set_amount(slot * comptime!(TICK_WORDS as u32), amount);
            Trade::store(
                &mut self.trades,
                self.capacity,
                slot,
                Trade {
                    claim,
                    offer,
                    amount,
                },
            );
        }
    }

    fn clear_claim(&mut self, claim: u32) {
        let group = self.claims.target(claim);
        let from = self.claims.before(claim);
        let slot = claim + rows_before(&self.offers, group, from, LineEnd::Start);
        self.claim_slots.set(claim, slot);
        let offer = rows_before(&self.offers, group, from, LineEnd::Finish);
        if !equal(self.claims.quantity(claim), zero())
            && self.offers.covers(offer, group)
            && lt(self.offers.before(offer), from)
        {
            self.settle(slot, claim, offer, from);
        }
    }

    fn clear_offer(&mut self, offer: u32) {
        let group = self.offers.target(offer);
        let from = self.offers.before(offer);
        let claim = rows_before(&self.claims, group, from, LineEnd::Finish);
        let started = rows_before(
            &self.claims,
            group,
            plus(from, ticks(1u32, 0u32)).value,
            LineEnd::Start,
        );
        let slot = offer + started;
        self.offer_slots.set(offer, slot);
        if !equal(self.offers.quantity(offer), zero()) && self.claims.covers(claim, group) {
            self.settle(slot, claim, offer, from);
        }
    }

    fn between(&self, slots: &Words, rows: u32, row: u32) -> Ticks {
        let mut end = self.claims.count() + self.offers.count();
        if row + 1 < rows {
            end = slots.get(row + 1);
        }
        minus(
            total_before(&self.served, end),
            total_before(&self.served, slots.get(row)),
        )
    }

    fn left(&self, side: &Segments, slots: &Words, row: u32) -> Ticks {
        minus(side.quantity(row), self.between(slots, side.count(), row))
    }
}

#[cube]
fn total_before(totals: &Words, slot: u32) -> Ticks {
    let mut total = zero();
    if slot > 0 {
        total = totals.amount((slot - 1) * comptime!(TICK_WORDS as u32));
    }
    total
}

#[system(threads)]
fn clear_orders(input: Config<ClearingInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    let at = row * comptime!(TICK_WORDS as u32);
    match comptime!(input.pass) {
        ClearingPass::Claims => {
            if row < input.claims.count() {
                input.clear_claim(row);
            }
        }
        ClearingPass::Offers => {
            if row < input.offers.count() {
                input.clear_offer(row);
            }
        }
        ClearingPass::ClaimsLeft => {
            if row < input.claims.count() {
                let left = input.left(&input.claims, &input.claim_slots, row);
                input.claims_left.set_amount(at, left);
            }
        }
        ClearingPass::OffersLeft => {
            if row < input.offers.count() {
                let left = input.left(&input.offers, &input.offer_slots, row);
                input.offers_left.set_amount(at, left);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Sorted<'a> {
    pub counts: &'a Counts,
    pub rows: &'a StreamStore,
}

pub struct Leftovers {
    pub claims: CubeTensor,
    pub offers: CubeTensor,
}

impl Clearing {
    pub fn trades(claims: &StreamStore, offers: &StreamStore) -> usize {
        claims.capacity + offers.capacity
    }

    pub fn run(
        &self,
        device: &Device,
        claims: Sorted<'_>,
        offers: Sorted<'_>,
        trades: &StreamStore,
    ) -> Leftovers {
        let demand = SegmentBuffers::new(device, claims, self.claims);
        let supply = SegmentBuffers::new(device, offers, self.offers);
        let served = device.empty(prefix_words(device, trades.capacity));
        device.clear(&served);
        trades.clear_flags(device);
        let claim_slots = device.empty(claims.rows.capacity);
        let offer_slots = device.empty(offers.rows.capacity);
        let left = Leftovers {
            claims: device.empty(claims.rows.capacity * TICK_WORDS),
            offers: device.empty(offers.rows.capacity * TICK_WORDS),
        };
        let launch = |pass, rows| {
            dispatch(device, clear_orders, Tiling::items(rows), {
                ClearingInputLaunch {
                    claims: demand.launch(),
                    offers: supply.launch(),
                    claim_slots: claim_slots.buffer_arg(),
                    offer_slots: offer_slots.buffer_arg(),
                    flags: trades.flags().buffer_arg(),
                    trades: trades.records().buffer_arg(),
                    served: served.buffer_arg(),
                    claims_left: left.claims.buffer_arg(),
                    offers_left: left.offers.buffer_arg(),
                    capacity: trades.capacity as u32,
                    terms: self.terms,
                    pass,
                }
            });
        };
        launch(ClearingPass::Claims, claims.rows.capacity);
        launch(ClearingPass::Offers, offers.rows.capacity);
        tick_prefix(device, &served, trades.capacity);
        launch(ClearingPass::ClaimsLeft, claims.rows.capacity);
        launch(ClearingPass::OffersLeft, offers.rows.capacity);
        left
    }
}

impl<A: Record, B: Record> Matching<A, B> for Clearing {
    type Output = Trade;

    fn run(&self, launch: OperatorRun<'_>, left: &StreamStore, right: &StreamStore) -> Result<()> {
        let sorted = |rows| Sorted {
            counts: launch.counts,
            rows,
        };
        Clearing::run(
            self,
            &launch.world.device,
            sorted(left),
            sorted(right),
            launch.output,
        );
        Ok(())
    }
}
