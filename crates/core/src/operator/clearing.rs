use super::prefix::{prefix_words, tick_prefix};
use super::segments::{SegmentBuffers, Segments};
use crate::{
    Ticks, record,
    stream::{Counts, FieldSpan, RecordLoad, StreamStore},
};
use bad_econ_compute::{
    Device,
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{ceildiv, equal, lt, minimum, minus, plus, ticks, zero},
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[record]
pub struct Trade {
    pub claim: u32,
    pub offer: u32,
    pub amount: Ticks,
}

#[derive(Clone, Copy, Debug)]
pub struct Side {
    pub group: FieldSpan,
    pub quantity: FieldSpan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Terms {
    Any,
    WithinLimit {
        limit: FieldSpan,
        price: FieldSpan,
    },
    Delivered {
        limit: FieldSpan,
        price: FieldSpan,
        claim: Site,
        offer: Site,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Site {
    pub x: FieldSpan,
    pub y: FieldSpan,
}

#[derive(CubeType, CubeLaunch, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fare {
    pub speed: u32,
    pub rate: u32,
    pub reach: u32,
}

impl Fare {
    pub const FREE: Self = Self {
        speed: 1,
        rate: 0,
        reach: u32::MAX,
    };

    pub(super) fn launch(self) -> FareLaunch {
        FareLaunch {
            speed: self.speed,
            rate: self.rate,
            reach: self.reach,
        }
    }
}

#[cube]
impl Fare {
    pub(super) fn cost(&self, distance: u32) -> u32 {
        ceildiv(distance, self.speed) * self.rate
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Clearing {
    pub claims: Side,
    pub offers: Side,
    pub terms: Terms,
    pub fare: Fare,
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

#[cube]
pub(super) fn gap(here: u32, there: u32) -> u32 {
    max(here, there) - min(here, there)
}

#[cube]
fn covers(side: &Segments, row: u32, group: u32) -> bool {
    row < side.count() && side.target(min(row, max(side.count(), 1) - 1)) == group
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
    fare: Fare,
    #[cube(comptime)]
    terms: Terms,
    #[cube(comptime)]
    pass: ClearingPass,
}

#[cube]
impl ClearingInput {
    fn agreed(&self, claim: u32, offer: u32) -> bool {
        match comptime!(self.terms) {
            Terms::Any => true,
            Terms::WithinLimit { limit, price } => {
                self.offers.word(offer, price) <= self.claims.word(claim, limit)
            }
            Terms::Delivered {
                limit,
                price,
                claim: here,
                offer: there,
            } => {
                let distance = gap(
                    self.claims.word(claim, comptime!(here.x)),
                    self.offers.word(offer, comptime!(there.x)),
                ) + gap(
                    self.claims.word(claim, comptime!(here.y)),
                    self.offers.word(offer, comptime!(there.y)),
                );
                let fare = self.fare.cost(distance);
                distance <= self.fare.reach
                    && self.offers.word(offer, price) + fare <= self.claims.word(claim, limit)
            }
        }
    }

    fn settle(&mut self, slot: u32, claim: u32, offer: u32, from: Ticks) {
        if self.agreed(claim, offer) {
            let until = minimum(self.claims.through(claim), self.offers.through(offer));
            let amount = minus(until, from);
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
            && covers(&self.offers, offer, group)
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
        if !equal(self.offers.quantity(offer), zero()) && covers(&self.claims, claim, group) {
            self.settle(slot, claim, offer, from);
        }
    }

    fn served_before(&self, slot: u32) -> Ticks {
        let mut served = zero();
        if slot > 0 {
            served = self
                .served
                .amount((slot - 1) * comptime!(TICK_WORDS as u32));
        }
        served
    }

    fn left(&self, side: &Segments, slots: &Words, row: u32) -> Ticks {
        let rows = side.count();
        let mut end = self.claims.count() + self.offers.count();
        if row + 1 < rows {
            end = slots.get(row + 1);
        }
        let served = minus(self.served_before(end), self.served_before(slots.get(row)));
        minus(side.quantity(row), served)
    }
}

struct ClearingKernel;

#[cube]
impl Kernel for ClearingKernel {
    type Input = ClearingInput;

    fn execute(mut input: ClearingInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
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
        let side = |sorted: Sorted<'_>, side: Side| {
            SegmentBuffers::new(
                device,
                sorted.counts,
                sorted.rows,
                side.group,
                side.quantity,
            )
        };
        let demand = side(claims, self.claims);
        let supply = side(offers, self.offers);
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
            ClearingKernel::launch_tiled(
                device,
                Tiling::whole(ITEMS, rows, device.workgroup()),
                |_| ClearingInputLaunch {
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
                    fare: self.fare.launch(),
                    terms: self.terms,
                    pass,
                },
            );
        };
        launch(ClearingPass::Claims, claims.rows.capacity);
        launch(ClearingPass::Offers, offers.rows.capacity);
        tick_prefix(device, &served, trades.capacity);
        launch(ClearingPass::ClaimsLeft, claims.rows.capacity);
        launch(ClearingPass::OffersLeft, offers.rows.capacity);
        left
    }
}

#[cfg(test)]
mod tests {
    use super::super::compact;
    use super::*;
    use crate::stream::Record;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use std::collections::BTreeMap;

    #[record]
    pub struct Claim {
        group: u32,
        wanted: Ticks,
        limit: u32,
    }

    #[record]
    pub struct Offer {
        group: u32,
        stock: Ticks,
        price: u32,
    }

    fn mixed(value: usize, span: usize) -> usize {
        (value.wrapping_mul(2_654_435_761) ^ (value >> 5)) % span
    }

    fn stream<R: Record>(
        device: &Device,
        counts: &Counts,
        hosts: &[R::Host],
        slot: usize,
    ) -> StreamStore {
        let capacity = hosts.len() + 9;
        let padded = hosts
            .iter()
            .copied()
            .chain(std::iter::repeat_n(hosts[0], capacity - hosts.len()))
            .collect::<Vec<_>>();
        let flags = (0..capacity.next_multiple_of(64)).map(|row| u32::from(row < hosts.len()));
        let words = flags
            .chain(R::encode(&padded, capacity))
            .collect::<Vec<_>>();
        let raw = StreamStore::over(device.tensor(&words), "raw", R::WORDS, capacity, 0);
        let dense = StreamStore::new::<R>(device, &format!("dense {slot}"), capacity, slot);
        compact::<R>(device, counts, &raw, &dense);
        dense
    }

    struct Cleared {
        trades: Vec<TradeHost>,
        claims_left: Vec<u64>,
        offers_left: Vec<u64>,
    }

    fn cleared(
        device: &Device,
        claims: &[ClaimHost],
        offers: &[OfferHost],
        terms: Terms,
    ) -> Result<Cleared> {
        let counts = Counts::new(device, 5);
        let demand = stream::<Claim>(device, &counts, claims, 1);
        let supply = stream::<Offer>(device, &counts, offers, 2);
        let capacity = Clearing::trades(&demand, &supply);
        let raw = StreamStore::new::<Trade>(device, "trades", capacity, 3);
        let dense = StreamStore::new::<Trade>(device, "dense trades", capacity, 4);
        let left = Clearing {
            claims: Side {
                group: FieldSpan::of::<claim::group>(),
                quantity: FieldSpan::of::<claim::wanted>(),
            },
            offers: Side {
                group: FieldSpan::of::<offer::group>(),
                quantity: FieldSpan::of::<offer::stock>(),
            },
            terms,
            fare: Fare::FREE,
        }
        .run(
            device,
            Sorted {
                counts: &counts,
                rows: &demand,
            },
            Sorted {
                counts: &counts,
                rows: &supply,
            },
            &raw,
        );
        compact::<Trade>(device, &counts, &raw, &dense);
        let mut trades = dense.download::<Trade>(device, &counts)?;
        trades.sort_by_key(|trade| (trade.claim, trade.offer));
        let amounts = |words: Vec<u32>, rows: usize| {
            words
                .chunks_exact(TICK_WORDS)
                .take(rows)
                .map(|pair| u64::from(pair[0]) | u64::from(pair[1]) << 32)
                .collect::<Vec<_>>()
        };
        Ok(Cleared {
            trades,
            claims_left: amounts(device.read(&left.claims)?, claims.len()),
            offers_left: amounts(device.read(&left.offers)?, offers.len()),
        })
    }

    fn assert_left(cleared: &Cleared, claims: &[ClaimHost], offers: &[OfferHost]) {
        let served = |rows: usize, row: fn(&TradeHost) -> u32| {
            cleared
                .trades
                .iter()
                .fold(vec![0; rows], |mut served, trade| {
                    served[row(trade) as usize] += trade.amount;
                    served
                })
        };
        let claims_left = claims
            .iter()
            .zip(served(claims.len(), |trade| trade.claim))
            .map(|(claim, served)| claim.wanted - served)
            .collect::<Vec<_>>();
        let offers_left = offers
            .iter()
            .zip(served(offers.len(), |trade| trade.offer))
            .map(|(offer, served)| offer.stock - served)
            .collect::<Vec<_>>();
        assert_eq!(cleared.claims_left, claims_left);
        assert_eq!(cleared.offers_left, offers_left);
    }

    fn in_turn(claims: &[ClaimHost], offers: &[OfferHost]) -> Vec<TradeHost> {
        let mut stock = offers.iter().map(|offer| offer.stock).collect::<Vec<_>>();
        claims
            .iter()
            .enumerate()
            .flat_map(|(claim, terms)| {
                let mut wanted = terms.wanted;
                offers
                    .iter()
                    .enumerate()
                    .filter(|(_, offer)| offer.group == terms.group)
                    .filter_map(|(offer, _)| {
                        let amount = wanted.min(stock[offer]);
                        wanted -= amount;
                        stock[offer] -= amount;
                        (amount > 0).then_some(TradeHost {
                            claim: claim as u32,
                            offer: offer as u32,
                            amount,
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn crowd(claims: usize, offers: usize, groups: usize) -> (Vec<ClaimHost>, Vec<OfferHost>) {
        let mut wanting = (0..claims)
            .map(|claim| ClaimHost {
                group: mixed(claim + 1, groups) as u32,
                wanted: mixed(claim + 7, 12) as u64,
                limit: 60 + mixed(claim + 3, 60) as u32,
            })
            .collect::<Vec<_>>();
        let mut offering = (0..offers)
            .map(|offer| OfferHost {
                group: mixed(offer + 5, groups) as u32,
                stock: (mixed(offer + 11, 40) * claims / offers.max(1) / 4) as u64,
                price: 50 + mixed(offer + 2, 60) as u32,
            })
            .collect::<Vec<_>>();
        wanting.sort_by_key(|claim| claim.group);
        offering.sort_by_key(|offer| (offer.group, offer.price));
        (wanting, offering)
    }

    #[test]
    fn clearing_matches_serving_claims_one_at_a_time_on_gpu() -> Result<()> {
        let device = device(64)?;
        for (claims, offers, groups) in [
            (1, 1, 1),
            (3_000, 40, 1),
            (2_500, 900, 37),
            (60, 2_000, 5),
            (4_000, 4_000, 700),
        ] {
            let (claims, offers) = crowd(claims, offers, groups);
            let cleared = cleared(&device, &claims, &offers, Terms::Any)?;
            assert_eq!(cleared.trades, in_turn(&claims, &offers));
            assert_left(&cleared, &claims, &offers);
        }
        Ok(())
    }

    #[test]
    fn claims_never_pay_above_their_limit_on_gpu() -> Result<()> {
        let device = device(64)?;
        let (claims, offers) = crowd(2_000, 300, 11);
        let terms = Terms::WithinLimit {
            limit: FieldSpan::of::<claim::limit>(),
            price: FieldSpan::of::<offer::price>(),
        };
        let agreed = in_turn(&claims, &offers)
            .into_iter()
            .filter(|trade| {
                offers[trade.offer as usize].price <= claims[trade.claim as usize].limit
            })
            .collect::<Vec<_>>();
        assert!(!agreed.is_empty());
        let cleared = cleared(&device, &claims, &offers, terms)?;
        assert_eq!(cleared.trades, agreed);
        assert_left(&cleared, &claims, &offers);
        Ok(())
    }

    #[test]
    fn shipments_share_the_capacity_of_each_rail_line_on_gpu() -> Result<()> {
        let device = device(64)?;
        let lines = 23u32;
        let capacity = |line: u32| u64::from(line * 97 % 1_000);
        let mut shipments = (0..9_000usize)
            .map(|shipment| ClaimHost {
                group: mixed(shipment, lines as usize) as u32,
                wanted: 1 + mixed(shipment + 9, 30) as u64,
                limit: 0,
            })
            .collect::<Vec<_>>();
        shipments.sort_by_key(|shipment| shipment.group);
        let trains = (0..lines)
            .map(|line| OfferHost {
                group: line,
                stock: capacity(line),
                price: 0,
            })
            .collect::<Vec<_>>();
        let booked = cleared(&device, &shipments, &trains, Terms::Any)?
            .trades
            .into_iter()
            .fold(BTreeMap::<u32, u64>::new(), |mut booked, trade| {
                *booked.entry(trade.offer).or_default() += trade.amount;
                booked
            });
        let wanted = shipments
            .iter()
            .fold(BTreeMap::<u32, u64>::new(), |mut wanted, shipment| {
                *wanted.entry(shipment.group).or_default() += shipment.wanted;
                wanted
            });
        (0..lines).for_each(|line| {
            assert_eq!(
                booked.get(&line).copied().unwrap_or(0),
                capacity(line).min(wanted[&line]),
                "line {line}"
            );
        });
        Ok(())
    }

    #[test]
    fn a_million_claims_on_one_spot_clear_at_once_on_gpu() -> Result<()> {
        let device = device(64)?;
        let (claims, offers) = crowd(1_000_000, 200, 1);
        let trades = cleared(&device, &claims, &offers, Terms::Any)?.trades;
        let wanted = claims.iter().map(|claim| claim.wanted).sum::<u64>();
        let stocked = offers.iter().map(|offer| offer.stock).sum::<u64>();
        assert_eq!(
            trades.iter().map(|trade| trade.amount).sum::<u64>(),
            wanted.min(stocked)
        );
        assert!(trades.len() <= claims.len() + offers.len());
        Ok(())
    }
}
