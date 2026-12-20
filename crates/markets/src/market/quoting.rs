use super::{
    pricing,
    search::quotes::{ShopIndex, ShopIndexLaunch},
};
use crate::*;
use bad_econ_core::{
    system,
    system::{Clock, Group, Res},
    table,
    table::{At, Extents, Key, KeyCount, Table},
    world::TableStore,
};
use bad_econ_world::host::{Books, Control, EconomyHost};
use burn_wgpu::CubeTensor;
use std::sync::Arc;

pub struct InputSlot;

impl Key for InputSlot {
    const COUNT: KeyCount = KeyCount::Fixed(pricing::REPLACEMENT_QUOTES as u32);
}

#[table]
pub struct InputQuote {
    price: Indexed<InputSlot, u32>,
}

pub fn requote_inputs(host: EconomyHost<'_>, spatial: &CubeTensor) {
    let config = host.config();
    let quotes = TableStore::new(
        host.device(),
        Arc::new(InputQuote::schema()),
        &Extents::default(),
        (config.actors - config.first_firm) as usize,
    );
    host.adopting([quotes])
        .play()
        .supply::<ShopIndex>(|| ShopIndexLaunch {
            words: spatial.buffer_arg(),
        })
        .run(quote_inputs)
        .run(apply_input_quotes);
}

#[system(over = InputQuote, per = InputSlot, lanes = Search)]
fn quote_inputs(
    mut quote: InputQuoteRow,
    slot: At<InputSlot>,
    books: Books,
    mut control: Control,
    tables: Res<MarketTables>,
    index: Res<ShopIndex>,
    clock: Clock,
    group: Group,
) {
    let buyer = books.later(quote.id().row());
    let speaks = group.leader();
    let price = pricing::ReplacementMarket::new(&index.get().words, clock.day(), group)
        .replacement(
            tables.get(),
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
