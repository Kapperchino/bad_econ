use super::clearing::{Fare, Purse, Side, Site, Sorted, Welcome, gap};
use super::segments::{SegmentBuffers, Segments};
use crate::stream::FieldSpan;
use bad_econ_compute::{
    Device,
    storage::words::{divide, equal, minimum, zero},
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
    pub purse: Purse,
    pub access: FieldSpan,
    pub price: FieldSpan,
    pub kind: FieldSpan,
    pub claim: Site,
    pub offer: Site,
    pub trip: Trip,
    pub fare: Fare,
    pub prices: PriceOrder,
}

#[derive(Clone, Copy, Debug)]
pub enum Trip {
    AtLeast(u32),
    Actual,
}

impl Trip {
    fn shortest(self) -> u32 {
        match self {
            Self::AtLeast(trips) => trips,
            Self::Actual => 0,
        }
    }

    fn rule(self) -> TripRule {
        match self {
            Self::AtLeast(_) => TripRule::AtLeast,
            Self::Actual => TripRule::Actual,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TripRule {
    AtLeast,
    Actual,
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
    shortest_trip: u32,
    fare: Fare,
    #[cube(comptime)]
    trip: TripRule,
    #[cube(comptime)]
    claim: Site,
    #[cube(comptime)]
    offer: Site,
    #[cube(comptime)]
    purse: Purse,
    #[cube(comptime)]
    access: FieldSpan,
    #[cube(comptime)]
    kind: FieldSpan,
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
fn last(side: &Segments, group: u32) -> u32 {
    max(side.past(group), 1) - 1
}

#[cube]
impl AdmissionInput {
    fn cost(&self, claim: u32, offer: u32) -> u32 {
        let trips = match comptime!(self.trip) {
            TripRule::AtLeast => self.shortest_trip,
            TripRule::Actual => {
                let east = gap(
                    self.claims.word(claim, comptime!(self.claim.x)),
                    self.offers.word(offer, comptime!(self.offer.x)),
                );
                let north = gap(
                    self.claims.word(claim, comptime!(self.claim.y)),
                    self.offers.word(offer, comptime!(self.offer.y)),
                );
                self.fare.trips(east + north)
            }
        };
        self.offers.word(offer, self.price)
            + trips * self.claims.word(claim, comptime!(self.purse.rate))
    }

    fn welcome(&self, claim: u32) -> Welcome {
        Welcome {
            access: self.claims.word(claim, self.access),
            limit: self.claims.word(claim, comptime!(self.purse.limit)),
        }
    }

    fn admit_claim(&mut self, claim: u32) {
        let group = self.claims.target(claim);
        let cheapest = match comptime!(self.prices) {
            PriceOrder::CheapestFirst => first(&self.offers, group),
            PriceOrder::DearestFirst => last(&self.offers, group),
        };
        let wanted = self.claims.quantity(claim);
        let mut admitted = zero();
        if matched(&self.offers, cheapest, group) {
            let cost = self.cost(claim, cheapest);
            if self
                .welcome(claim)
                .accepts(self.offers.word(cheapest, self.kind), cost)
            {
                admitted = minimum(
                    wanted,
                    divide(
                        self.claims.amount(claim, comptime!(self.purse.budget)),
                        max(cost, 1),
                    ),
                );
            }
        }
        if !equal(admitted, wanted) {
            self.claims.ration(claim, admitted);
        }
    }

    fn admit_offer(&mut self, offer: u32) {
        let group = self.offers.target(offer);
        let keenest = match comptime!(self.prices) {
            PriceOrder::CheapestFirst => last(&self.claims, group),
            PriceOrder::DearestFirst => first(&self.claims, group),
        };
        let mut admitted = false;
        if matched(&self.claims, keenest, group) {
            admitted = self.welcome(keenest).tolerates(
                self.offers.word(offer, self.kind),
                self.cost(keenest, offer),
            );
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
                    shortest_trip: self.trip.shortest(),
                    fare: self.fare.launch(),
                    trip: self.trip.rule(),
                    claim: self.claim,
                    offer: self.offer,
                    purse: self.purse,
                    access: self.access,
                    kind: self.kind,
                    price: self.price,
                    prices: self.prices,
                    pass,
                },
            );
        });
    }
}
