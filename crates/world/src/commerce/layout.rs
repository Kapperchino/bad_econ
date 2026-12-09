use super::listings::*;
use super::quote_slot;
use crate::configuration::{self};
use crate::regions;
use crate::*;
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::ledger::TickLayout;

pub const REGIONS: usize = regions::REGIONS;
pub const LISTINGS: usize = 8;
pub const FIRM_LANES: usize = 32;
pub(super) const FIRM_BLOCK: u32 = 256;
const PORTFOLIO_FIRM_BLOCK: u32 = 16 * FIRM_BLOCK;
pub const PARTNER_CAP: usize = 4;
pub const MASKS: usize = 2 * Good::COUNT;
pub(super) const HEADER: usize = Counter::SellerSource as usize + 1;
pub const OFFER_WORDS: usize = Column::ChargeHigh as usize + 1 - Column::Venue as usize;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Counter {
    MarketGood,
    Discoveries,
    Retries,
    RetryRequests,
    InitialOrders,
    SellerRetries,
    SellerSource,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscoveryPlan {
    Skip = 0,
    Compare = 1,
    Fill = 2,
    Retry = 3,
    Unset = u32::MAX,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListingClass {
    All = 0,
    Distributors = LISTINGS as u32,
    Factories = 2 * LISTINGS as u32,
    Farms = 3 * LISTINGS as u32,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrokerSettlement {
    Pending = 0,
    New = 1,
    Repeat = 2,
}
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Column {
    TopologyDirty,
    Venue,
    Seller,
    Parent,
    ParentSecond,
    ParentThird,
    Ask,
    Rate,
    QuantityLow,
    QuantityHigh,
    UnitScore,
    Risk,
    Proven,
    ChargeLow,
    ChargeHigh,
    Matched,
    DirectSeller,
    DirectQuantityLow,
    DirectQuantityHigh,
    DirectScoreLow,
    DirectScoreHigh,
    DirectReliable,
    DiscoveryPlan,
    PriceTarget,
    PriceTargetHigh,
    KnownVenue,
    FallbackLow,
    FallbackHigh,
    Shortfall,
    ShortfallLow,
    ShortfallHigh,
    FailedSeller,
    SupplierRisk,
    HouseholdRisk,
    HouseholdPeer,
    LiveAsk,
    LiveStockLow,
    LiveStockHigh,
    LiveFlags,
    Settlement,
    SettledValueLow,
    SettledValueHigh,
    RequestQuantity,
}

impl Column {
    pub(super) const COUNT: usize = Column::RequestQuantity as usize + 1;
}

#[derive(Clone, Copy)]
pub enum WideColumn {
    Quantity,
    DirectQuantity,
    DirectScore,
    PriceTarget,
    Charge,
    Fallback,
    Shortfall,
    LiveStock,
    SettledValue,
}

impl WideColumn {
    pub const fn low(self) -> Column {
        match self {
            Self::Quantity => Column::QuantityLow,
            Self::DirectQuantity => Column::DirectQuantityLow,
            Self::DirectScore => Column::DirectScoreLow,
            Self::PriceTarget => Column::PriceTarget,
            Self::Charge => Column::ChargeLow,
            Self::Fallback => Column::FallbackLow,
            Self::Shortfall => Column::ShortfallLow,
            Self::LiveStock => Column::LiveStockLow,
            Self::SettledValue => Column::SettledValueLow,
        }
    }

    pub const fn high(self) -> Column {
        match self {
            Self::Quantity => Column::QuantityHigh,
            Self::DirectQuantity => Column::DirectQuantityHigh,
            Self::DirectScore => Column::DirectScoreHigh,
            Self::PriceTarget => Column::PriceTargetHigh,
            Self::Charge => Column::ChargeHigh,
            Self::Fallback => Column::FallbackHigh,
            Self::Shortfall => Column::ShortfallHigh,
            Self::LiveStock => Column::LiveStockHigh,
            Self::SettledValue => Column::SettledValueHigh,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum BrokerField {
    Capacity,
    QuotedUnits,
    RequestCount,
    Reserved,
    SettledUnits,
    Customers,
    InitialRequests,
    SettledBefore,
    PriorOrders,
    ReservedOrders,
    LaborMinutes,
    Output,
    Listings,
    LocalDirty,
    FirstDirty,
    SecondDirty,
    EligibleListings,
    RequestedUnitsLow,
    RequestedUnitsHigh,
    RequestedFeesLow,
    RequestedFeesHigh,
    RequestedOverflow,
    Active,
}

impl BrokerField {
    pub const COUNT: usize = BrokerField::Active as usize + 1;
}

const _: () = assert!(
    BrokerField::RequestedUnitsHigh as usize == BrokerField::RequestedUnitsLow as usize + 1
        && BrokerField::RequestedFeesHigh as usize == BrokerField::RequestedFeesLow as usize + 1
);

word_layout!(pub struct FirmRow {
    columns: [u32; Column::COUNT] => COLUMNS,
    topology: [u32; MASKS] => TOPOLOGY,
    held: [u32; OFFER_WORDS] => HELD,
});

word_layout!(pub struct CustomerZone {
    demand: TickLayout => DEMAND,
    buyer: u32 => BUYER,
});

word_layout!(pub struct ListingQuote {
    ask: u32 => ASK,
    stock: TickLayout => STOCK,
});

word_layout!(pub struct BrokerRow {
    fields: [u32; BrokerField::COUNT] => FIELDS,
    customers: [CustomerZone; CUSTOMER_ZONES] => CUSTOMERS,
    quotes: [ListingQuote; LISTINGS] => QUOTES,
});

word_layout!(pub struct Route {
    seller: u32 => SELLER,
    referral: [u32; 3] => REFERRAL,
    proven: u32 => PROVEN,
});

word_layout!(pub struct PartnerDependency {
    peer: u32 => PEER,
    volume: TickLayout => VOLUME,
});

word_layout!(pub struct SiteDependency {
    x: u32 => X,
    y: u32 => Y,
    ask: u32 => ASK,
    stock: TickLayout => STOCK,
    model: u32 => MODEL,
});

word_layout!(pub struct ZoneDependency {
    customers: CustomerZone => CUSTOMERS,
    x: u32 => X,
    y: u32 => Y,
    model: u32 => MODEL,
});

word_layout!(pub struct BrokerTerms {
    quoted: u32 => QUOTED,
    margin: u32 => MARGIN,
    stock: TickLayout => STOCK,
    rate: u32 => RATE,
    administration: u32 => ADMINISTRATION,
    x: u32 => X,
    y: u32 => Y,
    freight_epoch: u32 => FREIGHT_EPOCH,
    shipment_speed: u32 => SHIPMENT_SPEED,
});

word_layout!(pub struct RouteFields {
    routes: [Route; STORED_LISTINGS] => ROUTES,
    owner: u32 => OWNER,
    terms: BrokerTerms => TERMS,
    enabled: u32 => ENABLED,
    partners: [PartnerDependency; PARTNER_CAP] => PARTNERS,
    sites: [SiteDependency; DIRECT_LISTINGS] => SITES,
    zones: [ZoneDependency; CUSTOMER_ZONES] => ZONES,
    published: u32 => PUBLISHED,
});

const _: () = assert!(RouteFields::WORDS == CACHE_WORDS && Route::WORDS == LISTING_WORDS);
const _: () = assert!(
    FirmRow::COLUMNS == 0
        && BrokerRow::FIELDS == 0
        && Route::SELLER == 0
        && PartnerDependency::PEER == 0
        && ZoneDependency::CUSTOMERS == 0
        && RouteFields::ROUTES == 0
);

#[cube]
pub fn padded_firms(firms: usize) -> usize {
    (firms + comptime!(FIRM_BLOCK as usize - 1)) / comptime!(FIRM_BLOCK as usize)
        * comptime!(FIRM_BLOCK as usize)
}

#[cube]
pub fn portfolio_firms(firms: usize) -> usize {
    (firms + comptime!(PORTFOLIO_FIRM_BLOCK as usize - 1))
        / comptime!(PORTFOLIO_FIRM_BLOCK as usize)
        * comptime!(PORTFOLIO_FIRM_BLOCK as usize)
}

#[cube]
pub fn firm_word(slot: usize, field: usize) -> usize {
    slot / FIRM_LANES * (FirmRow::WORDS * FIRM_LANES) + field * FIRM_LANES + slot % FIRM_LANES
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum BrokerList {
    Published,
    SellerRetries,
}

impl BrokerList {
    const COUNT: usize = BrokerList::SellerRetries as usize + 1;
}

const LIST_SLACK: usize = bad_econ_compute::gpu::device::MAX_WORKGROUP_SIZE as usize;
const MIN_BLOCK: usize = 32;

word_layout!(pub struct ListHeader {
    capacity: u32 => CAPACITY,
    blocks: u32 => BLOCKS,
});

#[derive(CubeType, Clone, Copy)]
pub struct GroupTable {
    pub grouped: usize,
    pub keys: usize,
    pub starts: usize,
}

#[derive(CubeType, Clone, Copy)]
pub struct Segment {
    pub start: u32,
    pub end: u32,
}

#[cube]
impl GroupTable {
    pub fn segment(&self, tables: &MarketTables, slot: u32) -> Segment {
        Segment {
            start: tables.price_table[self.starts + slot as usize],
            end: tables.price_table[self.starts + slot as usize + 1],
        }
    }

    pub fn item(&self, tables: &MarketTables, index: u32) -> u32 {
        tables.price_table[self.grouped + index as usize]
    }

    pub fn key(&self, tables: &MarketTables, index: u32) -> u32 {
        tables.price_table[self.keys + index as usize]
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct PriceTable {
    radius: u32,
    blocks: u32,
    households: u32,
}

#[cube]
impl PriceTable {
    pub fn new(config: &EconomyConfig) -> PriceTable {
        PriceTable {
            radius: config.search_radius,
            blocks: ceildiv(config.actors - config.first_firm, FIRM_BLOCK),
            households: config.first_firm,
        }
    }

    pub fn base(&self) -> usize {
        quote_slot(self.radius, (self.blocks * FIRM_BLOCK) as usize)
    }

    pub fn counter(&self, #[comptime] counter: Counter) -> usize {
        self.base() + comptime!(counter as usize)
    }

    pub fn firm_field(&self, slot: usize, field: usize) -> usize {
        self.base() + comptime!(HEADER) + firm_word(slot, field)
    }

    pub fn queue(&self) -> usize {
        self.base()
            + comptime!(HEADER)
            + self.blocks as usize * comptime!(FIRM_BLOCK as usize * FirmRow::WORDS)
    }

    pub fn rows(&self) -> usize {
        self.households as usize + (self.blocks * FIRM_BLOCK) as usize
    }

    pub fn household_risk(&self, seller: u32) -> usize {
        self.queue() + self.rows() + seller as usize
    }

    pub fn list_span(&self) -> usize {
        self.rows() + comptime!(LIST_SLACK)
    }

    pub fn firms(&self) -> usize {
        (self.blocks * FIRM_BLOCK) as usize
    }

    fn list_counts_words(&self) -> usize {
        self.list_span() / comptime!(MIN_BLOCK) + 1
    }

    fn list_words(&self) -> usize {
        comptime!(ListHeader::WORDS) + self.list_counts_words() + self.list_span()
    }

    pub fn list(&self, #[comptime] list: BrokerList) -> usize {
        self.household_risk(self.households) + comptime!(list as usize) * self.list_words()
    }

    pub fn list_counts(&self, #[comptime] list: BrokerList) -> usize {
        self.list(list) + comptime!(ListHeader::WORDS)
    }

    pub fn list_entries(&self, #[comptime] list: BrokerList) -> usize {
        self.list_counts(list) + self.list_counts_words()
    }

    pub fn discoveries(&self) -> usize {
        self.household_risk(self.households) + comptime!(BrokerList::COUNT) * self.list_words()
    }

    pub fn requests(&self) -> usize {
        self.discoveries() + self.list_span()
    }

    pub fn request_entries(&self) -> usize {
        self.requests() + 1
    }

    pub fn request_groups(&self) -> GroupTable {
        GroupTable {
            grouped: self.request_entries() + self.firms(),
            keys: self.request_entries() + 2 * self.firms(),
            starts: self.request_entries() + 3 * self.firms(),
        }
    }

    pub(super) fn end(&self) -> usize {
        self.request_entries() + 4 * self.firms() + 1
    }
}

impl PriceTable {
    pub(super) fn sized(radius: u32, firms: usize, households: usize) -> Self {
        Self {
            radius,
            blocks: firms.div_ceil(FIRM_BLOCK as usize) as u32,
            households: households as u32,
        }
    }

    pub fn of(config: &configuration::Configuration) -> Self {
        Self::sized(
            config.search_radius,
            (config.actors - config.first_firm) as usize,
            config.first_firm as usize,
        )
    }

    pub(super) fn exchange_words(firms: usize, households: usize) -> usize {
        let table = Self::sized(0, firms, households);
        table.end() - table.base()
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn first_row(self) -> usize {
        self.firm_field(0, 0)
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn column(self, slot: usize, column: Column) -> usize {
        self.firm_field(slot, column as usize)
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct BrokerTable {
    map: usize,
    brokers: u32,
    words: u32,
}

#[cube]
impl BrokerTable {
    pub fn new(config: &EconomyConfig) -> BrokerTable {
        BrokerTable {
            map: padded_firms((config.actors - config.first_firm) as usize),
            brokers: config.brokers,
            words: ceildiv(config.brokers, u32::BITS),
        }
    }

    pub fn region_starts(&self) -> usize {
        self.map
    }

    pub fn directory(&self) -> usize {
        self.map + comptime!(REGIONS + 1)
    }

    pub fn ranks(&self) -> usize {
        self.directory() + self.brokers as usize
    }

    pub fn region_offsets(&self) -> usize {
        self.ranks() + self.words as usize
    }

    pub fn members(&self) -> usize {
        self.region_offsets() + comptime!(REGIONS + 1)
    }

    pub fn masks(&self) -> usize {
        self.members() + self.brokers as usize
    }

    pub fn row(&self, slot: u32) -> usize {
        self.masks() + self.brokers as usize + slot as usize * comptime!(BrokerRow::WORDS)
    }

    pub fn route_book(&self, slot: u32, good: u32) -> usize {
        let stride = self.brokers as usize;
        self.masks()
            + stride
            + stride
                * (comptime!(BrokerRow::WORDS)
                    + (good - 1) as usize * comptime!(RouteFields::WORDS))
            + slot as usize
    }
}

impl BrokerTable {
    const BROKER_WORDS: usize = BrokerRow::WORDS + Good::COUNT * RouteFields::WORDS;

    pub fn sized(firms: usize, brokers: usize) -> Self {
        Self {
            map: padded_firms(firms),
            brokers: brokers as u32,
            words: brokers.div_ceil(u32::BITS as usize) as u32,
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn of(config: &configuration::Configuration) -> Self {
        Self::sized(
            (config.actors - config.first_firm) as usize,
            config.broker_directory.len(),
        )
    }

    pub(super) fn length(self) -> usize {
        self.row(0) + self.brokers as usize * Self::BROKER_WORDS
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn route_books(self, good: Good) -> std::ops::Range<usize> {
        let start = self.route_book(0, bad_econ_domain::codes::WordCode::word(good));
        start..start + self.brokers as usize * RouteFields::WORDS
    }
}
