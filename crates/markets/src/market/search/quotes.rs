use super::*;
use bad_econ_compute::{Device, capabilities::PlaneWidth, storage::rows::word_layout};

pub const QUOTE_BLOCK: u32 = 128;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum SearchLanes {
    Single,
    Plane,
}

impl SearchLanes {
    pub fn of(device: &Device) -> Self {
        match device.capabilities.plane_width() {
            PlaneWidth::Fixed(SEARCH_PLANE) => Self::Plane,
            _ => Self::Single,
        }
    }

    pub fn width(self) -> u32 {
        match self {
            Self::Single => 1,
            Self::Plane => SEARCH_PLANE,
        }
    }
}

pub const SEARCH_PLANE: u32 = 32;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum QuoteSource {
    FromLedger,
    Indexed,
    Masked,
}

pub const QUOTE_MASK_WORDS: u32 = HOUSEHOLD_SEARCH_SAMPLES.div_ceil(32);

word_layout!(
    pub struct QuotePair {
        primary: u32 => PRIMARY,
        secondary: u32 => SECONDARY,
    }
);

#[derive(CubeType)]
pub struct FirmQuotes {
    masks: u32,
}

#[cube]
impl FirmQuotes {
    pub fn new(firms: u32) -> Self {
        FirmQuotes {
            masks: comptime!(QuotePair::WORDS as u32) * firms,
        }
    }

    pub fn offer(&self, member: u32) -> u32 {
        comptime!(QuotePair::WORDS as u32) * member
    }

    fn mask(&self, rotation: u32, word: u32) -> u32 {
        self.masks + rotation * QUOTE_MASK_WORDS + word
    }
}

#[cube]
pub(crate) fn firm_cells(config: &EconomyConfig, cells: u32) -> SegmentCells {
    let segments = SpatialSegments::new(cells, config.actors);
    SegmentCells::new(segments.segment(SpatialSegment::Firms), cells)
}

#[cube]
pub(crate) fn index_offer_prices(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    spatial: &mut Words,
    parameters: &EconomyParameters,
    members: &Members,
) {
    let config = economy.ledger.config;
    let cells = SpatialGrid::trading(config).cell_count();
    let segment = firm_cells(config, cells);
    let firms = spatial.get(segment.total());
    let first = members.group * QUOTE_BLOCK;
    let mut member = first + members.unit;
    while member < min(first + QUOTE_BLOCK, firms) {
        let seller = spatial.get(segment.member(member));
        let quote = FirmQuotes::new(firms).offer(member);
        match comptime!(parameters.market) {
            MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                spatial.set(
                    offset_word(quote, QuotePair::PRIMARY),
                    pricing::offer_price(tables, economy, seller, good_word(Good::Coal)),
                );
                spatial.set(
                    offset_word(quote, QuotePair::SECONDARY),
                    pricing::offer_price(tables, economy, seller, good_word(Good::Wood)),
                );
            }
            _ => spatial.set(
                offset_word(quote, QuotePair::PRIMARY),
                pricing::offer_price(tables, economy, seller, parameters.traded_good()),
            ),
        }
        member += members.width;
    }
}

#[cube]
fn index_quote_masks(
    spatial: &mut Words,
    firms: u32,
    #[comptime] market: MarketFlag,
    members: &Members,
) {
    let rotation = members.item;
    let quotes = FirmQuotes::new(firms);
    if rotation < firms {
        let samples = min(firms, HOUSEHOLD_SEARCH_SAMPLES);
        for word in 0..QUOTE_MASK_WORDS {
            let mut mask = 0u32;
            for sample in word * 32..min(word * 32 + 32, samples) {
                let offset = quote_sample_offset(firms, sample);
                let shifted = rotation + offset;
                let member = select(shifted < firms, shifted, shifted - firms);
                let quote = quotes.offer(member);
                let mut available = spatial.get(offset_word(quote, QuotePair::PRIMARY));
                if comptime!(matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel))) {
                    available |= spatial.get(offset_word(quote, QuotePair::SECONDARY));
                }
                mask |= u32::cast_from(available > 0) << (sample % 32);
            }
            spatial.set(quotes.mask(rotation, word), mask);
        }
    }
}

#[cube]
fn quote_sample_offset(length: u32, sample: u32) -> u32 {
    let width = comptime!(HOUSEHOLD_SEARCH_SAMPLES);
    let spaced = sample * (length / width) + sample * (length % width) / width;
    select(length < width, sample, spaced)
}

#[derive(CubeType)]
pub struct QuoteSamples {
    length: u32,
    origin: u32,
    rotation: u32,
    offset_fits: bool,
}

#[cube]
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

    pub fn next(&self, spatial: &Words, start: u32, #[comptime] source: QuoteSource) -> u32 {
        let mut next = start;
        if comptime!(source == QuoteSource::Masked) && self.offset_fits {
            let quotes = FirmQuotes::new(self.length);
            let samples = self.count();
            let mut word = start / 32;
            let mut bits = 0u32;
            while bits == 0 && word * 32 < samples {
                bits = spatial.get(quotes.mask(self.rotation, word));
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

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
pub(super) fn index_shop_quotes(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    if search.running() {
        index_offer_prices(
            &search.tables,
            &EconomyView::new(&search.state, &search.actors, &search.config),
            &mut search.spatial,
            &search.parameters,
            &members,
        );
    }
}

#[system(threads)]
pub(super) fn mask_shop_quotes(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let mut search = MarketSearch::open(books, control, input.value);
    if search.running() {
        let firms = SpatialView::single_cell(&search.spatial, &search.config).firm_count();
        index_quote_masks(
            &mut search.spatial,
            firms,
            comptime!(search.parameters.market),
            &members,
        );
    }
}
