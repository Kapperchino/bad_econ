use crate::tables::{ActorRow, ActorView, EachGood, RingSlot};
use bad_econ_core::{Ticks, balanced, table::At};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct MarketPayment {
    pub amount: Ticks,
}

#[balanced]
impl MarketPayment {
    pub fn pay(&self, buyer: &mut ActorRow) {
        buyer.sub_cash(self.amount);
    }

    pub fn collect(&self, seller: &mut ActorRow) {
        seller.add_cash(self.amount);
    }
}

#[derive(CubeType)]
pub struct Grist {
    grain: At<EachGood>,
    flour: At<EachGood>,
    brought: Ticks,
    ground: Ticks,
    fee: Ticks,
}

#[cube]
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
        farmer.sub_cash(self.fee);
        farmer.sub_inventory(self.grain, self.brought);
        farmer.add_inventory(self.flour, self.ground);
        farmer.add_purchased(self.ground);
    }

    pub fn mill(&self, mill: &mut ActorRow) {
        mill.sub_inventory(self.flour, self.ground);
        mill.add_inventory(self.grain, self.brought);
        mill.add_cash(self.fee);
    }
}

#[derive(CubeType)]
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
        buyer.add_inventory(self.good, self.units);
        buyer.add_purchased(self.units);
    }
}

#[derive(CubeType)]
pub struct Consignment {
    pub good: At<EachGood>,
    pub units: Ticks,
}

#[derive(CubeType)]
pub struct Waiting {
    good: At<EachGood>,
    slot: At<RingSlot>,
}

#[derive(CubeType)]
pub struct Arrival {
    slot: At<RingSlot>,
}

#[cube]
impl Arrival {
    pub fn after(day: u32, days: u32, ring: u32) -> Self {
        let date = u64::cast_from(day) + u64::cast_from(days);
        let slot = u32::cast_from(date % u64::cast_from(max(ring, 1)));
        Arrival {
            slot: At::<RingSlot>::new(slot),
        }
    }
}

#[cube]
impl Waiting {
    pub fn for_trip(good: At<EachGood>, days: u32) -> Self {
        Waiting {
            good,
            slot: At::<RingSlot>::new(days),
        }
    }

    pub fn available(&self, buyer: &ActorView) -> Ticks {
        buyer.awaiting_cartage(self.good, self.slot)
    }

    pub fn dispatch(&self, buyer: &mut ActorRow, arrival: &Arrival, units: Ticks) {
        carry(buyer, self.good, self.slot, arrival.slot, units);
    }
}

#[cube]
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
        seller.sub_inventory(self.good, self.units);
    }

    fn reserve(&self, buyer: &mut ActorRow, slot: At<RingSlot>, days: u32) {
        buyer.add_goods_transit(self.good, self.units);
        buyer.add_transit(self.units);
        buyer.add_purchased(self.units);
        if days == 0 {
            buyer.add_shipments(self.good, slot, self.units);
        } else {
            buyer.add_awaiting_cartage(self.good, slot, self.units);
            buyer.add_road_freight(self.units);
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
    buyer.sub_awaiting_cartage(good, waiting, units);
    buyer.sub_road_freight(units);
    buyer.add_shipments(good, delivery, units);
}
