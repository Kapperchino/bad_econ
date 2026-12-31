use super::*;
use crate::market::eligibility::{Marketplace, Trader};
use bad_econ_core::{
    parallel::search::*,
    table,
    table::{At, Key, KeyCount, Ref},
};
use bad_econ_world::tables::{Actors, BidTrays, Firms};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum QuoteSource {
    Posted,
    Indexed,
    Masked,
}

pub const QUOTE_MASK_WORDS: u32 = HOUSEHOLD_SEARCH_SAMPLES.div_ceil(32);

pub struct MaskWord;

impl Key for MaskWord {
    const COUNT: KeyCount = KeyCount::Fixed(QUOTE_MASK_WORDS);
}

#[table]
pub struct ShopQuote {
    primary: u32,
    secondary: u32,
    mask: Indexed<MaskWord, u32>,
}

#[value]
pub struct Shops<'a> {
    pub firms: &'a FirmsByCell,
    pub quotes: &'a ShopQuotes,
    pub trays: &'a BidTrays,
    pub actors: &'a Actors,
    retail: &'a Firms,
}

#[calculation]
impl<'a> Shops<'a> {
    pub fn new(
        firms: &'a FirmsByCell,
        quotes: &'a ShopQuotes,
        trays: &'a BidTrays,
        actors: &'a Actors,
        retail: &'a Firms,
    ) -> Self {
        Shops::<'a> {
            firms,
            quotes,
            trays,
            actors,
            retail,
        }
    }

    pub fn keeper(&self, place: u32) -> Trader {
        Trader::at(self.actors, self.retail, self.firms.listed(place).row())
    }

    pub fn quote(&self, place: u32) -> ShopQuoteView {
        self.quotes.at(Ref::<ShopQuote>::new(place))
    }
}

#[calculation]
pub(crate) fn index_offer_price(
    market: &Marketplace<'_>,
    seller: &Trader,
    parameters: &EconomyParameters,
    quote: &mut ShopQuoteRow,
) {
    match const { parameters.market } {
        MarketFlag::Consumer(ConsumerMarket::Fuel) => {
            quote.primary = pricing::offered_price(market, seller, good_word(Good::Coal));
            quote.secondary = pricing::offered_price(market, seller, good_word(Good::Wood));
        }
        _ => {
            quote.primary = pricing::offered_price(market, seller, parameters.traded_good());
            quote.secondary = 0u32;
        }
    }
}

#[calculation]
pub(crate) fn index_quote_masks(quotes: &ShopQuotes, quote: &mut ShopQuoteRow) {
    let firms = quotes.count();
    let rotation = quote.id().row();
    let samples = min(firms, HOUSEHOLD_SEARCH_SAMPLES);
    for word in 0..QUOTE_MASK_WORDS {
        let mut mask = 0u32;
        for sample in word * 32..min(word * 32 + 32, samples) {
            let offset = quote_sample_offset(firms, sample);
            let shifted = rotation + offset;
            let member = select(shifted < firms, shifted, shifted - firms);
            let offered = quotes.at(Ref::<ShopQuote>::new(member));
            let available = offered.primary() | offered.secondary();
            mask |= ((available > 0) as u32) << (sample % 32);
        }
        quote.mask[At::<MaskWord>::new(word)] = mask;
    }
}

#[calculation]
fn quote_sample_offset(length: u32, sample: u32) -> u32 {
    let width = const { HOUSEHOLD_SEARCH_SAMPLES };
    let spaced = sample * (length / width) + sample * (length % width) / width;
    select(length < width, sample, spaced)
}

#[value]
pub struct QuoteSamples {
    length: u32,
    origin: u32,
    rotation: u32,
    offset_fits: bool,
}

#[calculation]
impl QuoteSamples {
    pub fn new(length: u32, origin: u32) -> Self {
        let divisor = max(length, 1);
        QuoteSamples {
            length,
            origin,
            rotation: origin % divisor,
            offset_fits: origin <= u32::MAX - (divisor - 1),
        }
    }

    pub fn rotation(&self) -> u32 {
        select(self.offset_fits, self.rotation, u32::MAX)
    }

    pub fn count(&self) -> u32 {
        min(self.length, HOUSEHOLD_SEARCH_SAMPLES)
    }

    pub fn member(&self, sample: u32) -> u32 {
        let offset = quote_sample_offset(self.length, sample);
        if self.offset_fits {
            let shifted = self.rotation + offset;
            select(shifted < self.length, shifted, shifted - self.length)
        } else {
            (offset + self.origin) % self.length
        }
    }

    pub fn next(&self, quotes: &ShopQuotes, start: u32, #[fixed] source: QuoteSource) -> u32 {
        let mut next = start;
        if (const { source == QuoteSource::Masked }) && self.offset_fits {
            let masks = quotes.at(Ref::<ShopQuote>::new(self.rotation));
            let samples = self.count();
            let mut word = start / 32;
            let mut bits = 0u32;
            while bits == 0 && word * 32 < samples {
                bits = masks.mask(At::<MaskWord>::new(word));
                if word == start / 32 {
                    bits &= u32::MAX << (start % 32);
                }
                word += 1;
            }
            next = select(bits == 0, samples, (word - 1) * 32 + bits.trailing_zeros());
        }
        next
    }
}

#[value]
pub struct AvailableQuotes<'a> {
    samples: &'a QuoteSamples,
    quotes: &'a ShopQuotes,
    #[fixed]
    source: QuoteSource,
}

#[calculation]
impl<'a> AvailableQuotes<'a> {
    pub fn new(
        samples: &'a QuoteSamples,
        quotes: &'a ShopQuotes,
        #[fixed] source: QuoteSource,
    ) -> Self {
        AvailableQuotes::<'a> {
            samples,
            quotes,
            source: const { source },
        }
    }
}

#[calculation]
impl<'a> Candidates for AvailableQuotes<'a> {
    fn next(&self, start: u32) -> u32 {
        self.samples.next(self.quotes, start, const { self.source })
    }
}
