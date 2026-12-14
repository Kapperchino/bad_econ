use super::clearing::{Delivery, Fare, Side, Sorted, distance, welcome};
use super::segments::{SegmentBuffers, Segments};
use crate::system;
use bad_econ_compute::{
    Device,
    storage::words::{divide, equal, minimum, zero},
    system::{Config, ITEMS, Members, Tiling, dispatch},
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
    pub delivery: Delivery,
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
    delivery: Delivery,
    #[cube(comptime)]
    prices: PriceOrder,
    #[cube(comptime)]
    pass: AdmissionPass,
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
            TripRule::Actual => self.fare.trips(distance(
                &self.claims,
                claim,
                &self.offers,
                offer,
                self.delivery,
            )),
        };
        self.offers.word(offer, comptime!(self.delivery.price))
            + trips * self.claims.word(claim, comptime!(self.delivery.purse.rate))
    }

    fn admit_claim(&mut self, claim: u32) {
        let group = self.claims.target(claim);
        let cheapest = match comptime!(self.prices) {
            PriceOrder::CheapestFirst => first(&self.offers, group),
            PriceOrder::DearestFirst => last(&self.offers, group),
        };
        let wanted = self.claims.quantity(claim);
        let mut admitted = zero();
        if self.offers.covers(cheapest, group) {
            let cost = self.cost(claim, cheapest);
            let kind = self.offers.word(cheapest, comptime!(self.delivery.kind));
            if welcome(&self.claims, claim, self.delivery).accepts(kind, cost) {
                admitted = minimum(
                    wanted,
                    divide(
                        self.claims
                            .amount(claim, comptime!(self.delivery.purse.budget)),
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
        if self.claims.covers(keenest, group) {
            admitted = welcome(&self.claims, keenest, self.delivery).tolerates(
                self.offers.word(offer, comptime!(self.delivery.kind)),
                self.cost(keenest, offer),
            );
        }
        if !admitted {
            self.offers.ration(offer, zero());
        }
    }
}

#[system(threads)]
fn admit_rows(input: Config<AdmissionInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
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

impl Admission {
    pub fn run(&self, device: &Device, claims: Sorted<'_>, offers: Sorted<'_>) {
        let demand = SegmentBuffers::new(device, claims, self.claims);
        let supply = SegmentBuffers::new(device, offers, self.offers);
        [
            (AdmissionPass::Claims, claims.rows.capacity),
            (AdmissionPass::Offers, offers.rows.capacity),
        ]
        .into_iter()
        .for_each(|(pass, rows)| {
            dispatch::<_, AdmissionInput>(
                device,
                admit_rows,
                Tiling::whole(ITEMS, rows, device.workgroup()),
                |_| AdmissionInputLaunch {
                    claims: demand.launch(),
                    offers: supply.launch(),
                    shortest_trip: self.trip.shortest(),
                    fare: self.fare.launch(),
                    trip: self.trip.rule(),
                    delivery: self.delivery,
                    prices: self.prices,
                    pass,
                },
            );
        });
    }
}
