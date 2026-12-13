use super::clearing::{Side, Sorted};
use super::segments::{SegmentBuffers, Segments};
use crate::stream::FieldSpan;
use bad_econ_compute::{
    Device,
    storage::words::zero,
    system::{ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PriceOrder {
    CheapestFirst,
    DearestFirst,
}

#[derive(Clone, Copy, Debug)]
pub struct Admission {
    pub claims: Side,
    pub offers: Side,
    pub limit: FieldSpan,
    pub price: FieldSpan,
    pub fare: u32,
    pub prices: PriceOrder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AdmissionPass {
    Claims,
    Offers,
}

#[derive(CubeType, CubeLaunch)]
struct AdmissionInput {
    claims: Segments,
    offers: Segments,
    fare: u32,
    #[cube(comptime)]
    limit: FieldSpan,
    #[cube(comptime)]
    price: FieldSpan,
    #[cube(comptime)]
    prices: PriceOrder,
    #[cube(comptime)]
    pass: AdmissionPass,
}

#[cube]
fn matched(side: &Segments, row: u32, group: u32) -> bool {
    row < side.count() && side.target(min(row, max(side.count(), 1) - 1)) == group
}

#[cube]
fn first(side: &Segments, group: u32) -> u32 {
    let mut first = 0u32;
    if group > 0 {
        first = side.past(group - 1);
    }
    first
}

#[cube]
impl AdmissionInput {
    fn admit_claim(&mut self, claim: u32) {
        let group = self.claims.target(claim);
        let cheapest = match comptime!(self.prices) {
            PriceOrder::CheapestFirst => first(&self.offers, group),
            PriceOrder::DearestFirst => max(self.offers.past(group), 1) - 1,
        };
        let mut admitted = false;
        if matched(&self.offers, cheapest, group) {
            admitted = self.offers.word(cheapest, self.price) + self.fare
                <= self.claims.word(claim, self.limit);
        }
        if !admitted {
            self.claims.ration(claim, zero());
        }
    }

    fn admit_offer(&mut self, offer: u32) {
        let group = self.offers.target(offer);
        let keenest = first(&self.claims, group);
        let mut admitted = false;
        if matched(&self.claims, keenest, group) {
            admitted = self.offers.word(offer, self.price) + self.fare
                <= self.claims.word(keenest, self.limit);
        }
        if !admitted {
            self.offers.ration(offer, zero());
        }
    }
}

struct AdmitRows;

#[cube]
impl Kernel for AdmitRows {
    type Input = AdmissionInput;

    fn execute(mut input: AdmissionInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                match comptime!(input.pass) {
                    AdmissionPass::Claims => {
                        if row < input.claims.count() {
                            input.admit_claim(row);
                        }
                    }
                    AdmissionPass::Offers => {
                        if row < input.offers.count() {
                            input.admit_offer(row);
                        }
                    }
                }
            }
        }
    }
}

impl Admission {
    pub fn run(&self, device: &Device, claims: Sorted<'_>, offers: Sorted<'_>) {
        let segments = |sorted: Sorted<'_>, side: Side| {
            SegmentBuffers::new(
                device,
                sorted.counts,
                sorted.rows,
                side.group,
                side.quantity,
            )
        };
        let demand = segments(claims, self.claims);
        let supply = segments(offers, self.offers);
        [
            (AdmissionPass::Claims, claims.rows.capacity),
            (AdmissionPass::Offers, offers.rows.capacity),
        ]
        .into_iter()
        .for_each(|(pass, rows)| {
            AdmitRows::launch_tiled(
                device,
                Tiling::whole(ITEMS, rows, device.workgroup()),
                |_| AdmissionInputLaunch {
                    claims: demand.launch(),
                    offers: supply.launch(),
                    fare: self.fare,
                    limit: self.limit,
                    price: self.price,
                    prices: self.prices,
                    pass,
                },
            );
        });
    }
}
