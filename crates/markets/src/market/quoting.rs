use super::{
    pricing,
    search::quotes::{ShopQuote, ShopQuotes, Shops},
};
use crate::*;
use bad_econ_core::{
    system,
    system::{Clock, Group},
    table,
    table::{At, Extents, Key, KeyCount, Table},
    world::TableStore,
};
use bad_econ_world::{
    host::{Books, Control},
    tables::BidTrays,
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
    books: Books,
    mut control: Control,
    tables: MarketTables,
    firms: FirmsByCell,
    quotes: ShopQuotes,
    trays: BidTrays,
    timetables: routing::Timetables,
    clock: Clock,
    group: Group,
) {
    let buyer = books.later(quote.id().row());
    let speaks = group.leader();
    let shops = Shops::new(&firms, &quotes, &trays);
    let price = pricing::ReplacementMarket::new(&shops, &timetables, clock.day(), group)
        .replacement(
            &tables,
            &mut control.words,
            &EconomyView::of(&books),
            buyer,
            slot.index(),
        );
    if speaks {
        quote.set_price(slot, price);
    }
}

#[system(over = InputQuote, per = InputSlot)]
fn apply_input_quotes(quote: InputQuoteRow, slot: At<InputSlot>, mut books: Books) {
    let price = quote.price(slot);
    if price > 0 {
        let mut ledger = Ledger::new(&books.words, &books.config);
        ledger.set_number_at(
            pricing::replacement_field(&books.config, slot.index()),
            books.later(quote.id().row()),
            price,
        );
    }
}
