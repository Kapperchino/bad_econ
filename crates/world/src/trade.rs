use crate::tables::{ActorRow, ActorView, EachGood, RingSlot};
use bad_econ_core::model::prelude::*;
use bad_econ_core::{Ticks, balanced, table::At};

#[value]
pub struct MarketPayment {
    pub amount: Ticks,
}

#[balanced]
impl MarketPayment {
    pub fn pay(&self, buyer: &mut ActorRow) {
        buyer.cash -= self.amount;
    }

    pub fn collect(&self, seller: &mut ActorRow) {
        seller.cash += self.amount;
    }
}

#[value]
pub struct Grist {
    grain: At<EachGood>,
    flour: At<EachGood>,
    brought: Ticks,
    ground: Ticks,
    fee: Ticks,
}

#[calculation]
impl Grist {
    pub fn new(brought: Ticks, ground: Ticks, fee: Ticks) -> Grist {
        Grist {
            grain: crate::stock::each_good(crate::good_word(crate::Good::Grain)),
            flour: crate::stock::each_good(crate::good_word(crate::Good::Flour)),
            brought,
            ground,
            fee,
        }
    }
}

#[balanced]
impl Grist {
    pub fn exchange(&self, farmer: &mut ActorRow) {
        farmer.cash -= self.fee;
        farmer.inventory[self.grain] -= self.brought;
        farmer.inventory[self.flour] += self.ground;
        farmer.purchased += self.ground;
    }

    pub fn mill(&self, mill: &mut ActorRow) {
        mill.inventory[self.flour] -= self.ground;
        mill.inventory[self.grain] += self.brought;
        mill.cash += self.fee;
    }
}

#[value]
pub struct Purchase {
    pub good: At<EachGood>,
    pub units: Ticks,
}

#[balanced]
impl Purchase {
    pub fn sell(&self, seller: &mut ActorRow) {
        seller.sub_stock(self.good, self.units);
    }

    pub fn collect(&self, buyer: &mut ActorRow) {
        buyer.inventory[self.good] += self.units;
        buyer.purchased += self.units;
    }
}

#[value]
pub struct Consignment {
    pub good: At<EachGood>,
    pub units: Ticks,
}

#[value]
pub struct Waiting {
    good: At<EachGood>,
    slot: At<RingSlot>,
}

#[value]
pub struct Arrival {
    slot: At<RingSlot>,
}

#[calculation]
impl Arrival {
    pub fn after(day: u32, days: u32, ring: u32) -> Self {
        let date = (day as u64) + (days as u64);
        let slot = (date % (max(ring, 1) as u64)) as u32;
        Arrival {
            slot: At::<RingSlot>::new(slot),
        }
    }
}

#[calculation]
impl Waiting {
    pub fn for_trip(good: At<EachGood>, days: u32) -> Self {
        Waiting {
            good,
            slot: At::<RingSlot>::new(days),
        }
    }

    pub fn available(&self, buyer: &ActorView) -> Ticks {
        buyer.awaiting_cartage[self.good][self.slot]
    }

    pub fn dispatch(&self, buyer: &mut ActorRow, arrival: &Arrival, units: Ticks) {
        carry(buyer, self.good, self.slot, arrival.slot, units);
    }
}

#[calculation]
impl Consignment {
    pub fn book(&self, buyer: &mut ActorRow, day: u32, days: u32, ring: u32) {
        let arrival = Arrival::after(day, 1u32, ring);
        let slot = At::<RingSlot>::new(select(days == 0, arrival.slot.index(), days));
        self.reserve(buyer, slot, days);
    }
}

#[balanced]
impl Consignment {
    pub fn ship(&self, seller: &mut ActorRow) {
        seller.inventory[self.good] -= self.units;
    }

    fn reserve(&self, buyer: &mut ActorRow, slot: At<RingSlot>, days: u32) {
        buyer.goods_transit[self.good] += self.units;
        buyer.transit += self.units;
        buyer.purchased += self.units;
        if days == 0 {
            buyer.shipments[self.good][slot] += self.units;
        } else {
            buyer.awaiting_cartage[self.good][slot] += self.units;
            buyer.road_freight += self.units;
        }
    }
}

#[balanced]
fn carry(
    buyer: &mut ActorRow,
    good: At<EachGood>,
    waiting: At<RingSlot>,
    delivery: At<RingSlot>,
    units: Ticks,
) {
    buyer.awaiting_cartage[good][waiting] -= units;
    buyer.road_freight -= units;
    buyer.shipments[good][delivery] += units;
}
