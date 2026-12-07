use crate::domain::{
    Economy, RetailAccount,
    calendar::DAYS_PER_YEAR,
    codes::word_codes,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use crate::simulation::economy::*;
use crate::simulation::storage::{
    codes::{code_word, field_word},
    rows::word_layout,
};

#[cube]
pub(in crate::simulation::economy) fn distributor(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is(EnterpriseModel::Distributor)
}

#[cube]
pub(in crate::simulation::economy) fn merchant(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger.code::<EnterpriseModel>(firm).bits()
        != code_word::<EnterpriseModel>(EnterpriseModel::Producer)
}

#[cube]
pub(in crate::simulation::economy) fn shop(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is(EnterpriseModel::Store)
}

#[cube]
pub(in crate::simulation::economy) fn household_seller(ledger: &Ledger<'_>, firm: u32) -> bool {
    comptime!(ledger.config.separate_stores == Feature::Disabled) || shop(ledger, firm)
}

#[cube]
pub(in crate::simulation::economy) fn retail_field(
    config: &EconomyConfig,
    good: u32,
    #[comptime] account: RetailAccount,
) -> u32 {
    config.fields - comptime!(RetailAccount::FIELDS as u32)
        + comptime!(account as u32 * Good::COUNT as u32)
        + good
        - 1
}

#[cube]
pub(super) fn batch_pay(ledger: &Ledger<'_>, firm: u32) -> Ticks {
    times32(
        ledger.number(Field::Wage, firm),
        ledger.number(Field::LaborMinutes, firm),
    )
}

#[cube]
pub(in crate::simulation::economy) fn cost_field(
    config: &EconomyConfig,
    output: u32,
    good: u32,
) -> u32 {
    select(
        output == good,
        field_word(Field::ReplacementCost),
        retail_field(config, good, comptime!(RetailAccount::Cost)),
    )
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum InventoryPolicy {
        Producer = 0 => PRODUCER_WORD,
        Distributor = 1 => DISTRIBUTOR_WORD,
        Seasonal = 2,
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum QuoteRule {
        Inventory = 0,
        DiscountToCost = 1 => DISCOUNT_TO_COST_WORD,
        CostPlusMargin = 2 => COST_PLUS_MARGIN_WORD,
        Scarcity = 3,
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FinishedStockPolicy {
        Market = 0,
        FirstOffer = 1 => FIRST_OFFER_WORD,
        Clearance = 2 => CLEARANCE_WORD,
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct PriceQuote {
    actor: u32,
    price: Ticks,
    precise: Ticks,
}

#[cube]
impl PriceQuote {
    pub(in crate::simulation::economy) fn load(ledger: &Ledger<'_>, actor: u32) -> Self {
        PriceQuote {
            actor,
            price: ledger.value(Field::Price, actor),
            precise: ledger.value(Field::PriceQuote, actor),
        }
    }

    pub(in crate::simulation::economy) fn adjust(
        &self,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        multiplier: u32,
    ) {
        let actor = self.actor;
        let config = ledger.config;
        let price = self.price;
        let previous = self.precise;
        let rounded = divide(
            plus(previous, ticks(PRICE_SCALE / 2, 0)).record(control),
            PRICE_SCALE,
        );
        let quote = select(
            equal(rounded, price),
            previous,
            times(price, PRICE_SCALE).record(control),
        );
        let next = divide(times(quote, multiplier).record(control), PRICE_SCALE);
        let next = minimum(
            maximum(next, times32(config.minimum_price, PRICE_SCALE)),
            times32(config.maximum_price, PRICE_SCALE),
        );
        ledger.set(Field::PriceQuote, actor, next);
        ledger.set(
            Field::Price,
            actor,
            divide(
                plus(next, ticks(PRICE_SCALE / 2, 0)).record(control),
                PRICE_SCALE,
            ),
        );
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct ProductOrders {
    pub requested: Ticks,
    pub unfilled: Ticks,
}

#[cube]
impl ProductOrders {
    pub fn load(ledger: &Ledger<'_>, control: &mut [u32], firm: u32, primary: u32) -> Self {
        let config = ledger.config;
        let mut unfilled = ledger.value(Field::Unfilled, firm);
        let mut requested = plus(ledger.value(Field::Sales, firm), unfilled).record(control);
        if merchant(ledger, firm) {
            requested = ledger.value_at(
                retail_field(config, primary, comptime!(RetailAccount::Orders)),
                firm,
            );
            unfilled = ledger.value(Field::PrimaryRetailUnfilled, firm);
        }
        ProductOrders {
            requested,
            unfilled,
        }
    }
}

#[cube]
pub(super) fn secondary_coverage(ledger: &Ledger<'_>, firm: u32) -> u32 {
    min(
        ledger.config.coverage,
        ledger.number(Field::StockCoverage, firm),
    )
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct MerchantCoverage {
    primary: u32,
    secondary: u32,
    harvest: u32,
    delivery: u32,
}

#[cube]
impl MerchantCoverage {
    pub fn new(ledger: &Ledger<'_>, firm: u32, day: u32) -> Self {
        let config = ledger.config;
        let reserve = ledger.number(Field::StockCoverage, firm);
        let harvest = if reserve > 1 && distributor(ledger, firm) {
            let date = day % comptime!(DAYS_PER_YEAR);
            min(
                reserve,
                config
                    .market_table
                    .get(comptime!(configuration::HARVEST_CALENDAR_START as u32) + date),
            )
        } else {
            0u32
        };
        MerchantCoverage {
            primary: reserve,
            secondary: secondary_coverage(ledger, firm),
            harvest,
            delivery: config.ring,
        }
    }

    fn days(&self, good: u32, ordinary: u32) -> u32 {
        select(
            farming::harvested_crop(good) && self.harvest > 0,
            self.harvest,
            ordinary,
        ) + self.delivery
    }

    pub fn secondary_days(&self, good: u32) -> u32 {
        self.days(good, self.secondary)
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct FirmPricing {
    firm: u32,
    good: u32,
}

#[cube]
impl FirmPricing {
    pub(in crate::simulation::economy) fn new(firm: u32, good: u32) -> Self {
        FirmPricing { firm, good }
    }

    fn packet_cost(&self, control: &mut [u32], ledger: &Ledger<'_>) -> Ticks {
        let firm = self.firm;
        let good = self.good;
        let config = ledger.config;
        let payroll = batch_pay(ledger, firm);
        let mut cost = select(
            farming::FarmSite::new(firm, good).is_farm(ledger) && config.home.harvest_days < 365,
            divide(
                times(payroll, farming::CropCalendar::new(config).paid_days(good)).record(control),
                365,
            ),
            payroll,
        );
        for input in 0..2u32 {
            if ledger.number_at(field_word(Field::FirstInput) + input, firm) > 0 {
                cost = plus(
                    cost,
                    times32(
                        ledger.number(Field::InputTicks, firm),
                        ledger.number_at(field_word(Field::FirstInputCost) + input, firm),
                    ),
                )
                .record(control);
            }
        }
        if merchant(ledger, firm) {
            cost = plus(
                cost,
                times32(
                    ledger.number(Field::OutputTicks, firm),
                    ledger.number(Field::ReplacementCost, firm),
                ),
            )
            .record(control);
        }
        cost
    }

    pub(in crate::simulation::economy) fn offers_delivery(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        buyer: u32,
        trip: u32,
        price: u32,
    ) -> bool {
        let delivery = railway::DeliveryRequest::new(economy, buyer, self.firm, trip);
        let quote = cartage::TransportQuote::new(economy, &delivery);
        self.offers_at_fare(
            tables,
            control,
            economy,
            buyer,
            price,
            quote.payment.seller_rate,
        )
    }

    pub(in crate::simulation::economy) fn offers_at_fare(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        buyer: u32,
        price: u32,
        fare: u32,
    ) -> bool {
        let ledger = &economy.ledger;
        let config = ledger.config;
        let kind = economy.actors.kind(self.firm);
        let clearance = super::distribution::FlourClearance::new(
            tables,
            ledger,
            self.firm,
            kind.output(),
            self.good,
            price,
        )
        .marked_down;
        let ordinary = comptime!(
            config.economy == Economy::Industrial && config.home_mode == Feature::Enabled
        ) && fare > 0
            && config.price_response > 0
            && self.good != good_word(Good::Construction);
        let seller_fare = if clearance {
            let trip = economy.actors.distance(buyer, self.firm);
            let road = cartage::FreightPayment::new(economy, buyer, self.firm, trip).seller_rate;
            max(fare, road)
        } else {
            fare
        };
        let mut offered = true;
        if seller_fare > 0 && (clearance || ordinary) {
            let output = max(ledger.number(Field::OutputTicks, self.firm), 1);
            let mut cost = zero();
            if !kind.is_household() {
                cost = if clearance {
                    batch_pay(ledger, self.firm)
                } else if merchant(ledger, self.firm) && self.good != kind.output() {
                    let payroll = batch_pay(ledger, self.firm);
                    let basis =
                        ledger.number_at(cost_field(config, kind.output(), self.good), self.firm);
                    plus(payroll, times32(output, basis)).record(control)
                } else {
                    self.packet_cost(control, ledger)
                };
            }
            let net = max(price, seller_fare) - seller_fare;
            offered = price >= seller_fare && !lt(times32(net, output), cost);
        }
        offered
    }

    pub(in crate::simulation::economy) fn freight_per_unit(
        ledger: &Ledger<'_>,
        firm: u32,
    ) -> Ticks {
        let cost = native(ledger.value(Field::OutboundFreight, firm));
        let sold = max(native(ledger.value(Field::Sales, firm)), 1);
        let average = cost / sold + u64::cast_from(cost % sold > 0);
        ticks(average as u32, (average >> 32) as u32)
    }

    pub(in crate::simulation::economy) fn covers_batch(
        &self,
        control: &mut [u32],
        ledger: &Ledger<'_>,
    ) -> bool {
        let firm = self.firm;
        let revenue = times32(
            ledger.number(Field::Price, firm),
            ledger.number(Field::OutputTicks, firm),
        );
        !lt(revenue, self.packet_cost(control, ledger))
    }

    fn quote_rule(
        &self,
        ledger: &Ledger<'_>,
        excess: Ticks,
        orders: &ProductOrders,
    ) -> Code<QuoteRule> {
        let firm = self.firm;
        let rule = if equal(excess, zero()) {
            let fulfilled = equal(orders.unfilled, zero())
                && (self.good <= good_word(Good::Bread) || equal(orders.requested, zero()));
            select(
                fulfilled,
                code_word::<QuoteRule>(QuoteRule::CostPlusMargin),
                code_word::<QuoteRule>(QuoteRule::Scarcity),
            )
        } else {
            let dealer = merchant(ledger, firm);
            let stale_retail = dealer
                && equal(orders.requested, zero())
                && lt(
                    ledger.value(Field::Demand, firm),
                    ledger.value(Field::BasicOutputTicks, firm),
                );
            let operating = (ledger.number(Field::FirstInput, firm) > 0 || dealer)
                && !stale_retail
                && ledger
                    .code::<EnterpriseState>(firm)
                    .is(EnterpriseState::Operating);
            select(
                operating,
                code_word::<QuoteRule>(QuoteRule::DiscountToCost),
                code_word::<QuoteRule>(QuoteRule::Inventory),
            )
        };
        Code::<QuoteRule>::load(rule)
    }

    fn response(
        &self,
        control: &mut [u32],
        ledger: &Ledger<'_>,
        excess: Ticks,
        orders: &ProductOrders,
        inventory_response: u32,
    ) -> u32 {
        let firm = self.firm;
        let config = ledger.config;
        let mut response = inventory_response;
        let repricing = self.quote_rule(ledger, excess, orders);
        if comptime!(config.economy == Economy::Industrial)
            && comptime!(config.home_mode == Feature::Enabled)
            && config.price_response > 0
            && repricing.is_not(QuoteRule::Inventory)
        {
            let freight = times(
                Self::freight_per_unit(ledger, firm),
                ledger.number(Field::OutputTicks, firm),
            )
            .record(control);
            let cost = plus(self.packet_cost(control, ledger), freight).record(control);
            let labor = batch_pay(ledger, firm);
            let margin_base = select(
                self.good <= good_word(Good::Bread)
                    && (ledger.number(Field::FirstInput, firm) > 0 || merchant(ledger, firm)),
                labor,
                cost,
            );
            let target = select(
                repricing.is(QuoteRule::DiscountToCost),
                cost,
                plus(cost, divide(margin_base, 4)).record(control),
            );
            let output = max(ledger.number(Field::OutputTicks, firm), 1);
            let quote = minimum(
                divide(plus(target, ticks(output - 1, 0)).record(control), output),
                ticks(config.maximum_price, 0),
            );
            let price = max(ledger.number(Field::Price, firm), 1);
            let next = plus(
                times32(price, POLICY_SCALE - config.price_response),
                times(quote, config.price_response).record(control),
            )
            .record(control);
            let correction = minimum(
                divide(
                    times(next, PRICE_SCALE / POLICY_SCALE).record(control),
                    price,
                ),
                ticks(u32::MAX, 0),
            )
            .extract(LOW_WORD);
            response = match repricing.bits() {
                QuoteRule::DISCOUNT_TO_COST_WORD => max(
                    inventory_response,
                    select(
                        equal(orders.requested, zero()),
                        min(correction, PRICE_SCALE),
                        correction,
                    ),
                ),
                QuoteRule::COST_PLUS_MARGIN_WORD => correction,
                _ => max(inventory_response, correction),
            };
        }
        response
    }

    fn finished_stock_policy(
        &self,
        ledger: &Ledger<'_>,
        orders: &ProductOrders,
    ) -> Code<FinishedStockPolicy> {
        let firm = self.firm;
        let stock = ledger.value_at(self.good, firm);
        let policy = if comptime!(ledger.config.economy == Economy::Industrial)
            && ledger.number(Field::FirstInput, firm) > 0
            && !equal(stock, zero())
            && equal(orders.requested, zero())
            && lt(
                ledger.value(Field::Demand, firm),
                ledger.value(Field::OutputTicks, firm),
            ) {
            select(
                equal(stock, ledger.value(Field::FinishedToday, firm)),
                code_word::<FinishedStockPolicy>(FinishedStockPolicy::FirstOffer),
                code_word::<FinishedStockPolicy>(FinishedStockPolicy::Clearance),
            )
        } else {
            code_word::<FinishedStockPolicy>(FinishedStockPolicy::Market)
        };
        Code::<FinishedStockPolicy>::load(policy)
    }

    pub(in crate::simulation::economy) fn reprice(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        ledger: &mut Ledger<'_>,
        excess: Ticks,
        orders: &ProductOrders,
        inventory_response: u32,
    ) {
        let config = ledger.config;
        let response = match self.finished_stock_policy(&*ledger, orders).bits() {
            FinishedStockPolicy::FIRST_OFFER_WORD => u32::new(comptime!(i64::from(PRICE_SCALE))),
            FinishedStockPolicy::CLEARANCE_WORD => {
                PRICE_SCALE
                    - (PRICE_SCALE - tables.price_table[0usize]) * config.price_response
                        / POLICY_SCALE
            }
            _ => self.response(control, &*ledger, excess, orders, inventory_response),
        };
        let quote = PriceQuote::load(&*ledger, self.firm);
        quote.adjust(ledger, control, response);
    }

    pub(in crate::simulation::economy) fn distributor_target(
        &self,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        demand: Ticks,
        day: u32,
    ) -> Ticks {
        let actor = self.firm;
        let config = economy.ledger.config;
        let coverage = MerchantCoverage::new(&economy.ledger, actor, day);
        let days = if self.good == good_word(Good::Grain) && shop(&economy.ledger, actor) {
            min(
                coverage.primary,
                farming::CropCalendar::new(config).on(day).days_to_harvest(),
            ) + config.ring
        } else {
            coverage.days(self.good, coverage.primary)
        };
        let daily = if self.good == good_word(Good::Grain) {
            let units = economy.ledger.number(Field::BasicOutputTicks, actor);
            let capacity = market::distribution::daily_handling_capacity(economy, actor);
            minimum(capacity, maximum(demand, ticks(units, 0)))
        } else {
            demand
        };
        times(daily, days).record(control)
    }

    pub(in crate::simulation::economy) fn inventory_target(
        &self,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        demand: Ticks,
        day: u32,
    ) -> Ticks {
        let firm = self.firm;
        let good = self.good;
        let config = economy.ledger.config;
        let policy = Code::<InventoryPolicy>::select(
            farming::FarmSite::new(firm, good).is_farm(&economy.ledger),
            Code::<InventoryPolicy>::of(InventoryPolicy::Seasonal),
            Code::<InventoryPolicy>::select(
                merchant(&economy.ledger, firm),
                Code::<InventoryPolicy>::of(InventoryPolicy::Distributor),
                Code::<InventoryPolicy>::of(InventoryPolicy::Producer),
            ),
        );
        match policy.bits() {
            InventoryPolicy::PRODUCER_WORD => {
                let daily = select(
                    good <= good_word(Good::Bread),
                    farming::production_target(control, demand),
                    demand,
                );
                let batch = economy.ledger.number(Field::OutputTicks, firm);
                plus(
                    times(daily, config.coverage).record(control),
                    ticks(max(batch, 1) - 1, 0),
                )
                .record(control)
            }
            InventoryPolicy::DISTRIBUTOR_WORD => {
                self.distributor_target(control, economy, demand, day)
            }
            _ => farming::CropCalendar::new(config)
                .on(day)
                .inventory_target(control, demand),
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn stocked<L: ReadLedger>(
    ledger: &L,
    actor: u32,
    good: u32,
) -> bool {
    good == good_word(Good::Housing)
        || good == good_word(Good::Railway)
        || !equal(ledger.value_at(good, actor), zero())
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum SearchLanes {
    Single,
    Plane,
}

pub(in crate::simulation) const SEARCH_PLANE: u32 = 32;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum QuoteSource {
    FromLedger,
    Indexed,
    Masked,
}

#[cube]
pub(in crate::simulation::economy) fn offer_price(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    seller: u32,
    good: u32,
) -> u32 {
    let status = economy.ledger.code::<EnterpriseState>(seller);
    let offered = if good == good_word(Good::Construction) {
        status.is(EnterpriseState::Operating)
    } else {
        household_production::offers(tables, economy, seller, good)
    };
    let available = (economy.actors.kind(seller).output() == good
        || merchant(&economy.ledger, seller))
        && status.before(EnterpriseState::Liquidating)
        && offered;
    if available {
        posted_price(economy, seller, good)
    } else {
        0u32
    }
}

#[cube]
pub(in crate::simulation::economy) fn posted_price(
    economy: &EconomyView<'_>,
    seller: u32,
    good: u32,
) -> u32 {
    let terms = household_production::TradeFields::new(
        &economy.actors,
        economy.ledger.config,
        seller,
        good,
    );
    economy.ledger.number_at(terms.price, seller)
}

pub(in crate::simulation) const QUOTE_MASK_WORDS: u32 = HOUSEHOLD_SEARCH_SAMPLES.div_ceil(32);

word_layout!(
    pub(in crate::simulation::economy) struct QuotePair {
        primary: u32 => PRIMARY,
        secondary: u32 => SECONDARY,
    }
);

#[derive(CubeType)]
pub(in crate::simulation::economy) struct FirmQuotes {
    offers: u32,
    masks: u32,
}

#[cube]
impl FirmQuotes {
    pub(in crate::simulation::economy) fn new(cells: u32, firms: u32) -> Self {
        let offers = cells + 1 + firms;
        FirmQuotes {
            offers,
            masks: offers + comptime!(QuotePair::WORDS as u32) * firms,
        }
    }

    pub(in crate::simulation::economy) fn offer(&self, member: u32) -> u32 {
        self.offers + comptime!(QuotePair::WORDS as u32) * member
    }

    fn mask(&self, rotation: u32, word: u32) -> u32 {
        self.masks + rotation * QUOTE_MASK_WORDS + word
    }
}

#[cube]
fn firm_cells(config: &EconomyConfig, cells: u32) -> SegmentCells {
    let segments = SpatialSegments::new(cells, config.actors);
    SegmentCells::new(segments.segment(SpatialSegment::Firms), cells)
}

#[cube]
pub(in crate::simulation::economy) fn index_offer_prices(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    spatial: &mut Words,
    parameters: &EconomyParameters,
    members: &Members,
) {
    let config = economy.ledger.config;
    let cells = indexing::market_grid(config).cell_count();
    let segment = firm_cells(config, cells);
    let firms = spatial.get(segment.total() as u32);
    let first = members.group * DISCOVERY_BLOCK;
    let mut member = first + members.unit;
    while member < min(first + DISCOVERY_BLOCK, firms) {
        let seller = spatial.get(segment.member(member) as u32);
        let quote = FirmQuotes::new(cells, firms).offer(member);
        match comptime!(parameters.market) {
            MarketFlag::Consumer(ConsumerMarket::Fuel) => {
                spatial.set(
                    offset_word(quote, QuotePair::PRIMARY),
                    offer_price(tables, economy, seller, good_word(Good::Coal)),
                );
                spatial.set(
                    offset_word(quote, QuotePair::SECONDARY),
                    offer_price(tables, economy, seller, good_word(Good::Wood)),
                );
            }
            _ => spatial.set(
                offset_word(quote, QuotePair::PRIMARY),
                offer_price(tables, economy, seller, parameters.traded_good()),
            ),
        }
        member += members.width;
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_quote_masks(
    spatial: &mut Words,
    firms: u32,
    #[comptime] market: MarketFlag,
    members: &Members,
) {
    let rotation = members.item;
    let quotes = FirmQuotes::new(1, firms);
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
pub(in crate::simulation::economy) struct QuoteSamples {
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
            let quotes = FirmQuotes::new(1, self.length);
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

pub(in crate::simulation) const REPLACEMENT_QUOTES: usize = 3;

#[cube]
pub(in crate::simulation::economy) fn replacement_field(input: u32) -> u32 {
    match input {
        0 | 1 => field_word(Field::FirstInputCost) + input,
        _ => field_word(Field::ReplacementCost),
    }
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct ReplacementMarket<'a> {
    spatial: &'a Words,
    day: u32,
}

#[cube]
impl<'a> ReplacementMarket<'a> {
    pub(in crate::simulation::economy) fn new(spatial: &'a Words, day: u32) -> Self {
        ReplacementMarket::<'a> { spatial, day }
    }

    pub(in crate::simulation::economy) fn replacement(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        buyer: u32,
        input: u32,
        #[comptime] lanes: SearchLanes,
    ) -> u32 {
        let ledger = &economy.ledger;
        let output = economy.actors.kind(buyer).output();
        let good = match input {
            0 | 1 => ledger.number_at(field_word(Field::FirstInput) + input, buyer),
            _ => select(
                merchant(ledger, buyer) && output != good_word(Good::Grain),
                output,
                0,
            ),
        };
        let mut quote = 0u32;
        if good > 0
            && output != 0
            && ledger
                .code::<EnterpriseState>(buyer)
                .before(EnterpriseState::Liquidating)
        {
            let stock = ledger.stock_with_transit(good, buyer).record(control);
            let batch = max(ledger.number(Field::InputTicks, buyer), 1);
            let stocked = comptime!(ledger.config.economy == Economy::Industrial)
                && input < 2
                && !lt(stock, ticks(batch, 0))
                && ledger.number_at(replacement_field(input), buyer) > 0;
            let orders = !equal(ledger.value(Field::Sales, buyer), zero())
                || !equal(ledger.value(Field::Unfilled, buyer), zero());
            if !stocked || orders {
                quote = self.quote(
                    tables,
                    control,
                    economy,
                    buyer,
                    good,
                    comptime!(QuoteSource::FromLedger),
                    comptime!(lanes),
                );
            }
        }
        quote
    }

    pub(in crate::simulation::economy) fn quote(
        &self,
        tables: &MarketTables,
        control: &mut [u32],
        economy: &EconomyView<'_>,
        buyer: u32,
        good: u32,
        #[comptime] quotes: QuoteSource,
        #[comptime] lanes: SearchLanes,
    ) -> u32 {
        let spatial = self.spatial;
        let config = economy.ledger.config;
        let grid = indexing::market_grid(config);
        let cells = grid.cell_count();
        let segment = firm_cells(config, cells);
        let mut buyer_access = 0u32;
        if config.railway.has_routes() {
            buyer_access = config.railway.access.get(buyer * 2 + 1);
        }
        let mut lane = 0u32;
        if comptime!(lanes == SearchLanes::Plane) {
            lane = UNIT_POS_PLANE;
        }
        let step = comptime!(match lanes {
            SearchLanes::Single => 1u32,
            SearchLanes::Plane => SEARCH_PLANE,
        });
        let columns = search::SearchAxis::around(economy.actors.x(buyer), config);
        let rows = search::SearchAxis::around(economy.actors.y(buyer), config);
        let mut quote = 0u32;
        let mut best = ticks(u32::MAX, u32::MAX);
        let mut order = max_word();
        let mut visited = 0u32;
        let mut row = rows.first;
        while row <= rows.last {
            let mut column = columns.first;
            while column <= columns.last {
                let cell = row * grid.side + column;
                let first = segment.cell(cell);
                let begin = spatial.get(first);
                let length = spatial.get(first + 1) - begin;
                let samples = QuoteSamples::new(length, self.day + buyer);
                let mut sample = samples.next(spatial, lane, comptime!(quotes));
                while sample < samples.count() {
                    let rotated = samples.member(sample);
                    let seller = spatial.get(segment.member(begin + rotated));
                    let price = match comptime!(quotes) {
                        QuoteSource::Indexed | QuoteSource::Masked => {
                            let firms = spatial.get(segment.total());
                            spatial.get(FirmQuotes::new(cells, firms).offer(begin + rotated))
                        }
                        QuoteSource::FromLedger => offer_price(tables, economy, seller, good),
                    };
                    if price > 0 && seller != buyer {
                        let trip = economy.actors.distance(buyer, seller);
                        let construction = good == good_word(Good::Construction);
                        if trip <= config.search_radius
                            && household_production::counterparty(
                                economy, buyer, seller, good, price, trip,
                            )
                            && FirmPricing::new(seller, good)
                                .offers_delivery(tables, control, economy, buyer, trip, price)
                        {
                            let shelf_price = economy.actors.kind(buyer).is_household();
                            let mut days = 0u32;
                            let mut delivered = price;
                            if !construction && !shelf_price {
                                let shipment = cartage::TransportQuote::new(
                                    economy,
                                    &railway::DeliveryRequest {
                                        buyer,
                                        seller,
                                        trip,
                                        buyer_access,
                                    },
                                );
                                days = shipment.route.days;
                                delivered = shipment.buyer_price(price);
                            }
                            let score =
                                plus(ticks(delivered, 0), times32(days, config.delivery_penalty))
                                    .record(control);
                            if lt(score, best) {
                                quote = delivered;
                                best = score;
                                order = visited + sample;
                            }
                        }
                    }
                    sample = samples.next(spatial, sample + step, comptime!(quotes));
                }
                visited += comptime!(HOUSEHOLD_SEARCH_SAMPLES);
                column += 1;
            }
            row += 1;
        }
        match comptime!(lanes) {
            SearchLanes::Single => quote,
            SearchLanes::Plane => {
                let high = best.extract(HIGH_WORD);
                let low = best.extract(LOW_WORD);
                let best_high = plane_min(high);
                let best_low = plane_min(select(high == best_high, low, u32::MAX));
                let first = plane_min(select(
                    high == best_high && low == best_low,
                    order,
                    u32::MAX,
                ));
                plane_min(select(order == first, quote, u32::MAX))
            }
        }
    }
}
