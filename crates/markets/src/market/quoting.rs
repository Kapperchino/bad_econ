use super::{
    eligibility::{Marketplace, Trader},
    pricing,
    search::quotes::{ShopQuote, ShopQuotes, Shops},
};
use crate::*;
use bad_econ_core::{
    system,
    system::{Clock, Group},
    table,
    table::{At, Extents, Key, KeyCount, Ref, Table, Unique},
    world::TableStore,
};
use bad_econ_world::{
    host::Control,
    tables::{Actor, Actors, BidTrays, Firms},
    world::World,
};
use std::sync::Arc;

pub struct InputSlot;

impl Key for InputSlot {
    const COUNT: KeyCount = KeyCount::Fixed(pricing::REPLACEMENT_QUOTES as u32);
}

#[table]
pub struct InputQuote {
    price: Indexed<InputSlot, u32>,
}

pub fn requote_inputs(world: &World) {
    let config = world.config();
    let quotes = TableStore::unwritten(
        &world.device,
        Arc::new(InputQuote::schema()),
        &Extents::default(),
        (config.actors - config.first_firm) as usize,
    );
    let unposted = TableStore::vacant::<ShopQuote>(&world.device);
    world
        .beside([quotes, unposted])
        .play()
        .run(quote_inputs)
        .run(apply_input_quotes);
}

#[system(over = InputQuote, per = InputSlot, lanes = Search)]
fn quote_inputs(
    mut quote: InputQuoteRow,
    slot: At<InputSlot>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    tables: MarketTables,
    places: FirmsByCell,
    quotes: ShopQuotes,
    trays: BidTrays,
    timetables: routing::Timetables,
    clock: Clock,
    group: Group,
) {
    let buyer = quoted_firm(&config, &quote).row();
    let speaks = group.leader();
    let market = Marketplace::new(&tables, &config, &profiles);
    let shops = Shops::new(&places, &quotes, &trays, &actors, &firms);
    let price = pricing::ReplacementMarket::new(&market, &shops, &timetables, clock.day(), group)
        .replacement(
            &Trader::at(&actors, &firms, buyer),
            slot.index(),
            &mut control.words,
        );
    if speaks {
        quote.set_price(slot, price);
    }
}

#[system(over = InputQuote, per = InputSlot)]
fn apply_input_quotes(
    quote: InputQuoteRow,
    slot: At<InputSlot>,
    config: EconomyConfig,
    actors: Actors,
) {
    let price = quote.price(slot);
    if price > 0 {
        let buyer = actors.claim(quoted_firm(&config, &quote));
        let mut cost = pricing::replacement_cell(&buyer.view(), slot.index());
        cost.set::<Ticks>(ticks(price, 0));
    }
}

#[cube]
fn quoted_firm(config: &EconomyConfig, quote: &InputQuoteRow) -> Unique<Actor> {
    Unique::<Actor>::assume(Ref::<Actor>::new(quote.id().row() + config.first_firm))
}
