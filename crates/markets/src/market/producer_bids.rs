use super::{
    assignment::{Carriage, SellerRows},
    manifest::Carried,
    posting::{Postings, SupplierMemory},
    purses::{Purse, PurseRule, Purses},
};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_compute::gpu::tensor::word_slice;
use bad_econ_compute::system::Tiling;
use bad_econ_core::{
    operator::{Fare, Ladder, PriceOrder, Sharing, Stand, Supply, TradeBook, TradeRows, Want},
    stream::{RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{
    Market,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use bad_econ_world::columns::by_product;
pub use bad_econ_world::commerce::bids::*;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
    transport::NetworkActivity,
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
            (Market::Input(Good::Grain | Good::Fodder), _, _)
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

pub struct BidMarket<'a> {
    pub market: usize,
    pub parameters: &'a EconomyParameters,
    pub sellers: SellerDirectory,
}

pub fn collect(
    host: &EconomyHost<'_>,
    spatial: &CubeTensor,
    parameters: &EconomyParameters,
    sellers: SellerDirectory,
    network: NetworkActivity,
    feedback: &CubeTensor,
) -> Result<Option<StreamStore>> {
    empty_mailboxes(host);
    Ok(collect_together(
        host,
        spatial,
        &Purses::earmarked(host),
        &[BidMarket {
            market: 0,
            parameters,
            sellers,
        }],
        network,
        feedback,
        |_| Ok(()),
    )?
    .into_iter()
    .flatten()
    .next())
}

pub fn empty_mailboxes(host: &EconomyHost<'_>) {
    let config = host.config();
    host.device().clear(&word_slice(
        &config.market_table,
        MAILBOX_START,
        config.actors as usize,
    ));
}

pub fn collect_together(
    host: &EconomyHost<'_>,
    spatial: &CubeTensor,
    purses: &Purses,
    markets: &[BidMarket<'_>],
    network: NetworkActivity,
    feedback: &CubeTensor,
    unsold: impl Fn(&BidMarket<'_>) -> Result<()>,
) -> Result<Vec<Option<StreamStore>>> {
    match host.config().producer_bids.count.min(markets.len()) {
        0 => Ok(Vec::new()),
        _ => clear(host, spatial, purses, markets, network, feedback, unsold),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mailbox {
    Kept,
    Unused,
}

impl Mailbox {
    fn of(market: MarketFlag) -> Self {
        match market {
            MarketFlag::Input(InputMarket::Grain) => Self::Kept,
            _ => Self::Unused,
        }
    }
}

struct Bids {
    urgent: StreamStore,
    spare: StreamStore,
    orders: StreamStore,
    sellers: SellerRows,
}

impl BidMarket<'_> {
    fn list(&self, host: &EconomyHost<'_>, spatial: &CubeTensor, purses: &Purses) -> Bids {
        let device = host.device();
        let config = host.config();
        let buyers = &config.producer_bids;
        let first_seller = match self.sellers {
            SellerDirectory::FarmsAndFirms => 0,
            SellerDirectory::Firms => config.first_firm,
        };
        let sellers = (config.actors - first_seller) as usize;
        let [urgent, spare] =
            ["urgent", "spare"].map(|label| StreamStore::new::<Supply>(device, label, sellers, 0));
        let orders = StreamStore::new::<Want>(device, "orders", buyers.count, 0);
        host.dispatch::<_, OrderInput>(list_orders, Tiling::items(buyers.count), |_| {
            OrderInputLaunch {
                tables: config.tables(),
                spatial: spatial.buffer_arg(),
                purse: purses.purse(self.market),
                rule: purses.rule(),
                firms: buyers.firms.buffer_arg(),
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                flags: orders.flags().buffer_arg(),
                records: orders.records().buffer_arg(),
                capacity: orders.capacity as u32,
                parameters: self.parameters.launch(),
            }
        });
        host.dispatch::<_, SurplusInput>(list_surplus, Tiling::items(sellers), |_| {
            SurplusInputLaunch {
                tables: config.tables(),
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                first_seller,
                urgent_flags: urgent.flags().buffer_arg(),
                urgent: urgent.records().buffer_arg(),
                spare_flags: spare.flags().buffer_arg(),
                spare: spare.records().buffer_arg(),
                capacity: sellers as u32,
                parameters: self.parameters.launch(),
            }
        });
        Bids {
            urgent,
            spare,
            orders,
            sellers: SellerRows {
                first: first_seller as usize,
                count: sellers,
            },
        }
    }

    fn carried(
        &self,
        host: &EconomyHost<'_>,
        bids: &Bids,
        book: &TradeBook,
        network: NetworkActivity,
    ) -> Result<Option<TradeBook>> {
        match network {
            NetworkActivity::Active => {
                Carriage {
                    buyers: &host.config().producer_bids.firms,
                    first_seller: bids.sellers.first,
                    book,
                    parameters: self.parameters,
                }
                .flag(host);
                Ok(TradeBook::flagged(host.device(), &[book])?
                    .into_iter()
                    .flatten()
                    .next())
            }
            NetworkActivity::Dormant => Ok(None),
        }
    }

    fn post(
        &self,
        host: &EconomyHost<'_>,
        bids: &Bids,
        book: &TradeBook,
        network: NetworkActivity,
        feedback: &CubeTensor,
    ) -> Result<Option<StreamStore>> {
        let carried = self.carried(host, bids, book, network)?;
        let buyers = &host.config().producer_bids;
        Postings {
            buyers: &buyers.firms,
            claims: buyers.count,
            sellers: bids.sellers,
            book,
            memory: match self.parameters.market {
                MarketFlag::Input(InputMarket::Grain) => SupplierMemory::Unused,
                _ => SupplierMemory::Kept,
            },
        }
        .post(host, self.parameters, feedback);
        if let Mailbox::Kept = Mailbox::of(self.parameters.market) {
            host.dispatch::<_, CollectionInput>(
                mark_collected,
                Tiling::items(buyers.count),
                |_| CollectionInputLaunch {
                    firms: buyers.firms.buffer_arg(),
                    trades: book.trades.records().buffer_arg(),
                    trade_count: book.trades.capacity as u32,
                    inbox: host.config().market_table.buffer_arg(),
                },
            );
        }
        Ok(carried.and_then(|carried| {
            Carried::manifest(
                host,
                &[Carried {
                    good: self.parameters.good,
                    buyers: &buyers.firms,
                    first_seller: bids.sellers.first,
                    book,
                    carried: &carried,
                }],
            )
        }))
    }
}

fn collection(config: &Configuration) -> Ladder<'_> {
    Ladder {
        levels: &config.towns.markets,
        want_bits: PRICE_BITS + LOT_BITS,
        supply_bits: PRICE_BITS + LOT_BITS,
        wants: Sharing::ProRata,
        supplies: Sharing::ProRata,
        prices: PriceOrder::DearestFirst,
        fare: Fare {
            speed: config.shipment_speed,
            reach: config.search_radius,
        },
    }
}

fn clear(
    host: &EconomyHost<'_>,
    spatial: &CubeTensor,
    purses: &Purses,
    markets: &[BidMarket<'_>],
    network: NetworkActivity,
    feedback: &CubeTensor,
    unsold: impl Fn(&BidMarket<'_>) -> Result<()>,
) -> Result<Vec<Option<StreamStore>>> {
    let device = host.device();
    let config = host.config();
    let bids = markets
        .iter()
        .map(|market| market.list(host, spatial, purses))
        .collect::<Vec<_>>();
    let stands = bids
        .iter()
        .map(|bids| Stand {
            wants: &bids.orders,
            supplies: vec![&bids.urgent, &bids.spare],
        })
        .collect::<Vec<_>>();
    let cleared = collection(config).clear_together(device, &stands, None)?;
    let books = cleared
        .iter()
        .map(|cleared| cleared.by_claim(device, config.producer_bids.count))
        .collect::<Vec<_>>();
    markets
        .iter()
        .zip(&books)
        .take(1)
        .filter(|(_, book)| book.is_none())
        .try_for_each(|(market, _)| unsold(market))?;
    markets
        .iter()
        .zip(&bids)
        .zip(&books)
        .map(|((market, bids), book)| {
            Ok(book
                .as_ref()
                .map(|book| market.post(host, bids, book, network, feedback))
                .transpose()?
                .flatten())
        })
        .collect()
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
    Actor::batch_crew,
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
                kind: 0u32,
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
                kind: 0u32,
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
    purse: Purse,
    #[cube(comptime)]
    rule: PurseRule,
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
    Actor::batch_crew,
    Actor::opening_minutes,
    Actor::premises_rent,
    Actor::storage_space,
    Actor::maintenance_work,
    Actor::maintenance_days,
    Actor::installed_tools,
    Actor::plant_method,
    Actor::pending_capacity,
    Actor::reserved_plots,
    Actor::active_method,
    Actor::baking_remainder,
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::cartage_payable,
    Actor::cash,
    Actor::construction_remaining,
    Actor::requested_work,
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
    Actor::first_input_ticks,
    Actor::second_input_ticks,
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
    Actor::purchased,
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
    Actor::wage,
    Actor::workers_per_plot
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
                comptime!(input.value.rule),
            );
            if order.search {
                let power = input.value.purse.spendable(buyer, order.purchasing_power);
                let good = parameters.traded_good();
                let price = pricing::posted_price(&economy, buyer, good);
                limit = select(
                    price > 0,
                    market::distribution::resale_ceiling(&economy, buyer, good),
                    input.value.tables.opening_price(good - 1),
                );
                amount = min(
                    min(whole(order.wanted), whole(divide(power, max(limit, 1)))),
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
                    access: 1u32,
                    limit,
                    rate: cartage::rate(&books.config, parameters.traded_good(), 1),
                    x,
                    y,
                    amount: ticks(amount, 0),
                    budget: times32(amount, limit),
                },
            );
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
        && (output == good || by_product(output) == good)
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

#[derive(CubeType, CubeLaunch)]
struct CollectionInput {
    firms: Words,
    trades: Words,
    trade_count: u32,
    inbox: Words,
}

#[system(threads)]
fn mark_collected(mut input: Config<CollectionInput>, members: Members) {
    let slot = members.item;
    if slot < input.value.firms.len() {
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        if trades.holds(trades.first(slot), slot) {
            let buyer = input.value.firms.get(slot);
            input
                .value
                .inbox
                .set(comptime!(MAILBOX_START as u32) + buyer, 1u32);
        }
    }
}
