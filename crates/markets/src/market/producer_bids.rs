use crate::settlement::InputGoods;
use crate::*;
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_compute::gpu::tensor::word_slice;
use bad_econ_compute::parallel::{
    Reduction,
    scatter::{Folds, ScatterGroups, ScatterSink, ScatterSlots, SinkOffsets},
};
use bad_econ_compute::system::Tiling;
use bad_econ_core::{
    operator::{Fare, Ladder, PriceOrder, Rung, Sharing, Supply, Trade, Want},
    stream::{Counts, RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{
    Market,
    enterprise::{CommercialNetworks, EnterpriseState},
    railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY,
};
pub use bad_econ_world::commerce::bids::*;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

const VALUE_LIMIT: u32 = u32::MAX / 2;
const PRICE_BITS: u32 = 17;
const LOT_BITS: u32 = 8;

#[derive(Clone, Copy)]
pub enum SellerDirectory {
    FarmsAndFirms,
    Firms,
}

impl SellerDirectory {
    pub fn for_market(
        networks: CommercialNetworks,
        market: Market,
        home: HomeProduction,
    ) -> Option<Self> {
        match (market, home, networks) {
            (Market::Input(Good::Grain), _, _)
            | (Market::Input(Good::Bread), HomeProduction::Available, _) => {
                Some(Self::FarmsAndFirms)
            }
            (Market::Input(good), _, CommercialNetworks::Enabled)
                if !matches!(good, Good::Construction | Good::Housing | Good::Railway) =>
            {
                Some(Self::Firms)
            }
            _ => None,
        }
    }
}

pub fn collect(
    host: &EconomyHost<'_>,
    spatial: &CubeTensor,
    parameters: &EconomyParameters,
    sellers: SellerDirectory,
) -> Result<()> {
    match host.config().producer_bids.count {
        0 => Ok(()),
        _ => clear(host, spatial, parameters, sellers),
    }
}

fn clear(
    host: &EconomyHost<'_>,
    spatial: &CubeTensor,
    parameters: &EconomyParameters,
    directory: SellerDirectory,
) -> Result<()> {
    let device = host.device();
    let config = host.config();
    let bids = &config.producer_bids;
    let first_seller = match directory {
        SellerDirectory::FarmsAndFirms => 0,
        SellerDirectory::Firms => config.first_firm,
    };
    let sellers = (config.actors - first_seller) as usize;
    device.clear(&word_slice(
        &config.market_table,
        MAILBOX_START,
        config.actors as usize,
    ));
    let [urgent, spare] =
        ["urgent", "spare"].map(|label| StreamStore::new::<Supply>(device, label, sellers, 0));
    let orders = StreamStore::new::<Want>(device, "orders", bids.count, 0);
    let each_seller = || Tiling::whole(ITEMS, sellers, device.workgroup());
    host.dispatch::<_, OrderInput>(
        list_orders,
        Tiling::whole(ITEMS, bids.count, device.workgroup()),
        |_| OrderInputLaunch {
            tables: config.tables(),
            spatial: spatial.buffer_arg(),
            firms: bids.firms.buffer_arg(),
            towns: config.towns.towns.buffer_arg(),
            grid: config.towns.grid().launch(),
            flags: orders.flags().buffer_arg(),
            records: orders.records().buffer_arg(),
            capacity: orders.capacity as u32,
            parameters: parameters.launch(),
        },
    );
    host.dispatch::<_, SurplusInput>(list_surplus, each_seller(), |_| SurplusInputLaunch {
        tables: config.tables(),
        towns: config.towns.towns.buffer_arg(),
        grid: config.towns.grid().launch(),
        first_seller,
        urgent_flags: urgent.flags().buffer_arg(),
        urgent: urgent.records().buffer_arg(),
        spare_flags: spare.flags().buffer_arg(),
        spare: spare.records().buffer_arg(),
        capacity: sellers as u32,
        parameters: parameters.launch(),
    });
    let cleared = Ladder {
        levels: &config.towns.markets,
        want_bits: PRICE_BITS + LOT_BITS,
        supply_bits: PRICE_BITS + LOT_BITS,
        wants: Sharing::ProRata,
        supplies: Sharing::ProRata,
        prices: PriceOrder::DearestFirst,
        fare: Fare {
            speed: config.shipment_speed,
            rate: CART_BILLABLE_MINUTES_PER_UNIT_DAY * config.starting_wage,
            reach: config.search_radius,
        },
    }
    .run(device, &orders, &[&urgent, &spare])?;
    match cleared.rungs.as_slice() {
        [] => (),
        rungs => deliver(host, parameters, first_seller, rungs),
    }
    [urgent, spare]
        .iter()
        .zip(&cleared.supplies_left)
        .for_each(|(offered, left)| {
            host.dispatch::<_, SaleInput>(record_sales, each_seller(), |_| SaleInputLaunch {
                flags: offered.flags().buffer_arg(),
                records: offered.records().buffer_arg(),
                left: left.buffer_arg(),
                first_seller,
                capacity: sellers as u32,
                parameters: parameters.launch(),
            })
        });
    Ok(())
}

fn deliver(
    host: &EconomyHost<'_>,
    parameters: &EconomyParameters,
    first_seller: u32,
    rungs: &[Rung],
) {
    let device = host.device();
    let config = host.config();
    let bids = &config.producer_bids;
    let trades = rungs.iter().map(|rung| rung.trades.capacity).sum::<usize>();
    let keys = bids.count * config.ring as usize;
    let deliveries = ScatterGroups::over(
        device.empty(ScatterGroups::words(trades, keys)),
        trades,
        keys,
    );
    rungs.iter().fold(0, |first_delivery, rung| {
        let capacity = rung.trades.capacity;
        host.dispatch::<_, DeliveryInput>(
            price_deliveries,
            Tiling::whole(ITEMS, capacity, device.workgroup()),
            |_| DeliveryInputLaunch {
                firms: bids.firms.buffer_arg(),
                first_seller,
                trades: rung.trades.records().buffer_arg(),
                counts: rung.counts.words.buffer_arg(),
                count_word: Counts::count_word(rung.trades.slot) as u32,
                capacity: capacity as u32,
                deliveries: deliveries.buffer.buffer_arg(),
                first_delivery: first_delivery as u32,
                all_deliveries: trades as u32,
                parameters: parameters.launch(),
            },
        );
        first_delivery + capacity
    });
    deliveries.reduce(
        device,
        Folds {
            first: Reduction::Sum,
            second: Reduction::Sum,
        },
        ScatterSink::Pair,
        &bids.collection,
        SinkOffsets {
            primary: 0,
            secondary: 0,
        },
    );
    host.dispatch::<_, ReceiptInput>(
        receive_orders,
        Tiling::whole(ITEMS, bids.count, device.workgroup()),
        |_| ReceiptInputLaunch {
            tables: config.tables(),
            firms: bids.firms.buffer_arg(),
            collection: bids.collection.buffer_arg(),
            inbox: config.market_table.buffer_arg(),
            parameters: parameters.launch(),
        },
    );
}

#[cube]
fn whole(amount: Ticks) -> u32 {
    select(
        amount.extract(HIGH_WORD) > 0,
        u32::MAX,
        amount.extract(LOW_WORD),
    )
}

#[cube]
fn dearest_first(price: u32, seed: u32) -> u32 {
    let highest = comptime!((1u32 << PRICE_BITS) - 1);
    (highest - min(price, highest)) << comptime!(LOT_BITS)
        | mix(seed) >> comptime!(u32::BITS - LOT_BITS)
}

#[derive(CubeType, CubeLaunch)]
struct SurplusInput {
    tables: MarketTables,
    towns: Words,
    grid: SpatialGrid,
    first_seller: u32,
    urgent_flags: Words,
    urgent: Words,
    spare_flags: Words,
    spare: Words,
    capacity: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::baking_remainder,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cash,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::food_price,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::living_members,
    Actor::nutrition_need,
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
fn list_surplus(
    mut books: Books,
    mut control: Control,
    mut input: Config<SurplusInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let tables = &input.value.tables;
    let parameters = &input.value.parameters;
    let seller = input.value.first_seller + members.item;
    if seller < books.config.actors {
        let mut economy = EconomyView::of(&books);
        let surplus = surplus_offer(tables, &economy, parameters, seller);
        let mut urgent = 0u32;
        let mut spare = 0u32;
        let mut price = 0u32;
        if surplus.eligible {
            let ask = Ask::for_seller(tables, &economy, seller, parameters.traded_good());
            if ask.price > 0 && !equal(ask.stock, zero()) {
                let need = ask.need(&mut economy, &mut control.words, parameters, &surplus);
                let stock = min(whole(ask.stock), comptime!(VALUE_LIMIT) / ask.price);
                price = ask.price;
                urgent = min(whole(need), stock);
                spare = stock - urgent;
            }
        }
        let x = books.actors.x(seller);
        let y = books.actors.y(seller);
        let home = input.value.towns.get(input.value.grid.cell_at(x, y));
        let rank = dearest_first(price, seller ^ parameters.settlement_rotation);
        let capacity = input.value.capacity;
        offer(
            &mut input.value.urgent_flags,
            &mut input.value.urgent,
            capacity,
            Supply {
                owner: members.item,
                home,
                node: 0u32,
                rank,
                price,
                x,
                y,
                amount: ticks(urgent, 0),
            },
        );
        offer(
            &mut input.value.spare_flags,
            &mut input.value.spare,
            capacity,
            Supply {
                owner: members.item,
                home,
                node: 0u32,
                rank,
                price,
                x,
                y,
                amount: ticks(spare, 0),
            },
        );
    }
}

#[cube]
fn offer(flags: &mut Words, records: &mut Words, capacity: u32, supply: Supply) {
    let row = supply.owner;
    let offered = !equal(supply.amount, zero());
    flags.set(row, u32::cast_from(offered));
    if offered {
        Supply::store(records, capacity, row, supply);
    }
}

#[derive(CubeType, CubeLaunch)]
struct OrderInput {
    tables: MarketTables,
    spatial: Words,
    firms: Words,
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    capacity: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::active_method,
    Actor::baking_remainder,
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::cartage_payable,
    Actor::cash,
    Actor::construction_remaining,
    Actor::crop_work,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::first_input,
    Actor::first_input_cost,
    Actor::food_need,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_sales,
    Actor::hours,
    Actor::household_budget,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::living_members,
    Actor::mill_steam_access,
    Actor::nutrition_need,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::plan,
    Actor::price,
    Actor::rail_built,
    Actor::rail_ledger,
    Actor::rent_arrears,
    Actor::replacement_cost,
    Firm::retail_demand,
    Firm::retail_earmarked,
    Actor::retail_margin,
    Firm::retail_position,
    Firm::retail_quote,
    Firm::retail_rival,
    Actor::sales,
    Actor::second_input,
    Actor::second_input_cost,
    Actor::slots,
    Actor::stock_coverage,
    Actor::wage
))]
fn list_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<OrderInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let parameters = &input.value.parameters;
    let slot = members.item;
    if slot < input.value.firms.len() {
        let buyer = input.value.firms.get(slot);
        let mut economy = EconomyView::of(&books);
        let mut amount = 0u32;
        let mut limit = 0u32;
        if pricing::distributor(&economy.ledger, buyer)
            && economy
                .ledger
                .code::<EnterpriseState>(buyer)
                .is(EnterpriseState::Operating)
        {
            let order = PurchaseRequest::new(
                &input.value.tables,
                &mut economy,
                &input.value.spatial,
                &mut control.words,
                parameters,
                buyer,
            );
            if order.search {
                let good = parameters.traded_good();
                let price = pricing::posted_price(&economy, buyer, good);
                limit = select(
                    price > 0,
                    market::distribution::restock_ceiling(&economy, buyer, good),
                    input.value.tables.opening_price(good - 1),
                );
                amount = min(
                    min(
                        whole(order.wanted),
                        whole(divide(order.purchasing_power, max(limit, 1))),
                    ),
                    comptime!(VALUE_LIMIT) / max(limit, 1),
                );
            }
        }
        let listed = limit > 0 && amount > 0;
        input.value.flags.set(slot, u32::cast_from(listed));
        if listed {
            let x = books.actors.x(buyer);
            let y = books.actors.y(buyer);
            Want::store(
                &mut input.value.records,
                input.value.capacity,
                slot,
                Want {
                    owner: slot,
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: dearest_first(limit, buyer),
                    limit,
                    x,
                    y,
                    amount: ticks(amount, 0),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct DeliveryInput {
    firms: Words,
    first_seller: u32,
    trades: Words,
    counts: Words,
    count_word: u32,
    capacity: u32,
    deliveries: Words,
    first_delivery: u32,
    all_deliveries: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(Actor::grain_quote, Actor::price, Firm::retail_quote))]
fn price_deliveries(mut books: Books, mut input: Config<DeliveryInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let item = members.item;
    let delivery = input.value.first_delivery + item;
    let slots = ScatterSlots::new(0u32, input.value.all_deliveries);
    if item < input.value.counts.get(input.value.count_word) {
        let trade = Trade::load(&input.value.trades, input.value.capacity, item);
        let economy = EconomyView::of(&books);
        let seller = input.value.first_seller + trade.offer;
        let buyer = input.value.firms.get(trade.claim);
        let terms = eligibility::TradeFields::new(
            &economy.actors,
            config,
            seller,
            input.value.parameters.traded_good(),
        );
        let units = trade.amount.extract(LOW_WORD);
        let band = ceildiv(
            economy.actors.distance(buyer, seller),
            config.shipment_speed,
        );
        slots.store(
            &mut input.value.deliveries,
            delivery,
            trade.claim * config.ring + band,
            units,
            units * economy.ledger.number_at(terms.price, seller),
        );
    } else if item < input.value.capacity {
        slots.clear(&mut input.value.deliveries, delivery);
    }
}

#[derive(CubeType, CubeLaunch)]
struct SaleInput {
    flags: Words,
    records: Words,
    left: Words,
    first_seller: u32,
    capacity: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(Actor::grain_quote, Actor::price, Firm::retail_quote),
    writes(
        Actor::cash,
        Actor::grain_sales,
        Actor::inventory,
        Actor::pipeline,
        Actor::sales
    )
)]
fn record_sales(
    mut books: Books,
    mut control: Control,
    mut input: Config<SaleInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    let seller = input.value.first_seller + row;
    if seller < books.config.actors {
        let mut sold = 0u32;
        if input.value.flags.get(row) != 0 {
            let offered = Supply::load(&input.value.records, input.value.capacity, row).amount;
            let left = input.value.left.amount(row * comptime!(TICK_WORDS as u32));
            sold = minus(offered, left).extract(LOW_WORD);
        }
        if sold > 0 {
            sell(
                &mut EconomyView::of(&books),
                &mut control.words,
                &input.value.parameters,
                seller,
                sold,
            );
        }
    }
}

#[cube]
fn sell(
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    seller: u32,
    sold: u32,
) {
    let config = economy.ledger.config;
    let terms =
        eligibility::TradeFields::new(&economy.actors, config, seller, parameters.traded_good());
    let quantity = ticks(sold, 0);
    let proceeds = times32(sold, economy.ledger.number_at(terms.price, seller));
    economy
        .ledger
        .increase(control, Field::Cash, seller, proceeds);
    let stock = economy.ledger.value_at(terms.stock, seller);
    economy
        .ledger
        .set_at(terms.stock, seller, minus(stock, quantity));
    economy
        .ledger
        .increase_at(control, terms.sales, seller, quantity);
}

#[derive(CubeType)]
struct Receipt {
    units: Ticks,
    paid: Ticks,
    escrow: Ticks,
    road: Ticks,
}

#[cube]
impl Receipt {
    fn empty() -> Receipt {
        Receipt {
            units: zero(),
            paid: zero(),
            escrow: zero(),
            road: zero(),
        }
    }

    fn book(
        &mut self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: u32,
        band: u32,
        units: u32,
        paid: u32,
    ) {
        let config = economy.ledger.config;
        let quantity = ticks(units, 0);
        if units > 0 {
            let field = cartage::booking_field(
                config,
                parameters.traded_good(),
                parameters.day,
                max(band, 1),
                band,
            );
            economy.ledger.increase_at(control, field, buyer, quantity);
        }
        self.units = plus(self.units, quantity).record(control);
        self.paid = plus(self.paid, ticks(paid, 0)).record(control);
        self.escrow =
            plus(self.escrow, times32(units, cartage::rate(config, band))).record(control);
        self.road = plus(self.road, select(band > 0, quantity, zero())).record(control);
    }

    fn settle(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: u32,
    ) {
        let good = parameters.traded_good();
        let cost = plus(self.paid, self.escrow).record(control);
        let cash = economy.ledger.value(Field::Cash, buyer);
        if lt(cash, cost) {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        economy.ledger.set(Field::Cash, buyer, positive(cash, cost));
        economy
            .ledger
            .increase(control, Field::DeliveryEscrow, buyer, self.escrow);
        economy
            .ledger
            .increase(control, Field::RoadFreight, buyer, self.road);
        economy
            .ledger
            .increase_good(control, GoodAccount::Transit, good, buyer, self.units);
        economy
            .ledger
            .increase(control, Field::Transit, buyer, self.units);
        economy
            .ledger
            .increase(control, Field::Purchased, buyer, self.units);
        let delivered = CheckedTicks::ceiling_ratio(cost, 1, max(self.units.extract(LOW_WORD), 1))
            .record(control);
        InputGoods::record_cost(&mut economy.ledger, &economy.actors, buyer, good, delivered);
    }
}

#[derive(CubeType, CubeLaunch)]
struct ReceiptInput {
    tables: MarketTables,
    firms: Words,
    collection: Words,
    inbox: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(
    reads(
        Actor::enterprise_model,
        Actor::first_input,
        Actor::inventory,
        Actor::second_input
    ),
    writes(
        Actor::awaiting_cartage,
        Actor::cash,
        Actor::delivery_escrow,
        Actor::first_input_cost,
        Actor::goods_transit,
        Actor::purchased,
        Actor::replacement_cost,
        Firm::retail_cost,
        Actor::road_freight,
        Actor::second_input_cost,
        Actor::shipments,
        Actor::transit
    )
)]
fn receive_orders(
    mut books: Books,
    mut control: Control,
    mut input: Config<ReceiptInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let config = &books.config;
    let parameters = &input.value.parameters;
    let slot = members.item;
    if slot < input.value.firms.len() {
        let buyer = input.value.firms.get(slot);
        let mut economy = EconomyView::of(&books);
        let mut receipt = Receipt::empty();
        for band in 0..config.ring {
            let at = 2 * (slot * config.ring + band);
            receipt.book(
                &mut economy,
                &mut control.words,
                parameters,
                buyer,
                band,
                input.value.collection.get(at),
                input.value.collection.get(at + 1),
            );
            input.value.collection.set(at, 0u32);
            input.value.collection.set(at + 1, 0u32);
        }
        if !equal(receipt.units, zero()) {
            receipt.settle(&mut economy, &mut control.words, parameters, buyer);
            input
                .value
                .tables
                .mark_ring_occupancy(buyer, parameters.traded_good() - 1);
            input
                .value
                .inbox
                .set(comptime!(MAILBOX_START as u32) + buyer, 1u32);
        }
    }
}

#[derive(CubeType)]
struct Ask {
    seller: u32,
    price: u32,
    stock: Ticks,
}

#[cube]
impl Ask {
    fn for_seller(tables: &MarketTables, economy: &EconomyView<'_>, seller: u32, good: u32) -> Ask {
        let terms =
            eligibility::TradeFields::new(&economy.actors, economy.ledger.config, seller, good);
        let price = economy.ledger.number_at(terms.price, seller);
        Ask {
            seller,
            price,
            stock: positive(
                economy.ledger.value_at(terms.stock, seller),
                eligibility::reserve(tables, economy, seller, good),
            ),
        }
    }

    fn need(
        &self,
        economy: &mut EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        surplus: &SurplusOffer,
    ) -> Ticks {
        let config = economy.ledger.config;
        let mut need = zero();
        if surplus.household && parameters.traded_good() == good_word(Good::Grain) {
            let meals = times32(
                economy.ledger.number(Field::NutritionNeed, self.seller),
                food::HouseholdRation::shopping_days(config) + 1,
            );
            let farm = home_production::HouseholdFarm::new(
                &mut economy.ledger,
                self.seller,
                parameters.day,
            );
            need = farm.grain_to_fund_meals(control, meals);
        }
        need
    }
}

#[cube]
fn surplus_offer(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    seller: u32,
) -> SurplusOffer {
    let config = economy.ledger.config;
    let output = economy.actors.kind(seller).bits();
    let good = parameters.traded_good();
    let household = output == 0 && economy.ledger.number(Field::LandPlots, seller) > 0;
    let producer = (good == good_word(Good::Grain)
        || comptime!(matches!(
            config.commercial_networks,
            CommercialNetworks::Enabled
        )))
        && output == good
        && !pricing::merchant(&economy.ledger, seller);
    SurplusOffer {
        household,
        eligible: (household || producer) && eligibility::offers(tables, economy, seller, good),
    }
}

#[derive(CubeType)]
struct SurplusOffer {
    household: bool,
    eligible: bool,
}

#[cube]
pub(crate) fn collected(config: &EconomyConfig, buyer: u32) -> bool {
    config
        .market_table
        .get(comptime!(MAILBOX_START as u32) + buyer)
        > 0
}
