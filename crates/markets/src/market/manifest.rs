use super::posting::Deals;
use crate::*;
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{TradeRows, join, sort_whole},
    stream::{FieldSpan, StreamStore},
    system,
    system::{Config, RowId},
};
use bad_econ_world::{
    transport::{Consignment, consignment},
    world::World,
};

pub struct Shipped;

impl List for Shipped {
    type Row = Consignment;
}

pub fn manifest(world: &World, shipped: &[StreamStore]) -> Result<Option<StreamStore>> {
    let device = &world.device;
    Ok(join::<Consignment>(device, shipped)?.map(|consignments| {
        sort_whole::<Consignment>(
            device,
            &consignments,
            FieldSpan::of::<consignment::buyer>(),
            u32::BITS - world.config().actors.leading_zeros(),
        )
    }))
}

#[cube]
fn bought(deals: &TradeRows, row: u32, buyer: u32) -> u32 {
    let mut at = row;
    while at > 0 && deals.holds(at - 1, buyer) {
        at -= 1;
    }
    let mut bought = 0u32;
    while deals.holds(at, buyer) {
        bought += deals.trade(at).amount.extract(LOW_WORD);
        at += 1;
    }
    bought
}

#[system(over = Listed<Deals>)]
pub fn consign_deals(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    timetables: routing::Timetables,
    terms: Config<EconomyParameters>,
    deals: Listed<Deals>,
    mut shipped: Listing<Shipped>,
) {
    let deals = deals.trades();
    let deal = deals.trade(id.row);
    let good = terms.value.traded_good();
    let claim_at = profiles.at(Ref::new(deal.claim)).location();
    let trip = claim_at.distance(&profiles.at(Ref::new(deal.offer)).location());
    let delivery = routing::Delivery::new(deal.claim, deal.offer, trip, good);
    if routing::route(&config, &timetables, &delivery).networked() {
        shipped.list(Consignment {
            buyer: deal.claim,
            seller: deal.offer,
            good,
            bought: bought(&deals, id.row, deal.claim),
            amount: deal.amount,
        });
    }
}
