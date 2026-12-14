use super::{
    alarms::Alarms,
    demand::{ConsumerQuotes, ConsumerReserves, PurchaseRequest},
    earmarks,
    search::quotes::{self, QUOTE_BLOCK, QuoteSource},
};
use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::{configuration::Configuration, *};
use bad_econ_compute::{gpu::tensor::word_slice, system::Tiling};
use bad_econ_core::{
    operator::{Pool, Room},
    system,
    system::Config,
};
use bad_econ_world::{
    host::{Books, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

const WHOLE: u32 = 1_000_000;
const PRECISE: u64 = 1 << 40;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum PurseRule {
    Earmarked,
    Shared,
}

#[derive(CubeType, CubeLaunch)]
pub struct Purse {
    #[cube(comptime)]
    rule: PurseRule,
    shares: Words,
    first_share: u32,
    first_buyer: u32,
}

#[cube]
impl Purse {
    pub fn spendable(&self, buyer: u32, power: Ticks) -> Ticks {
        match comptime!(self.rule) {
            PurseRule::Earmarked => power,
            PurseRule::Shared => {
                ratio_fixed(
                    power,
                    self.shares.get(self.first_share + buyer - self.first_buyer),
                    WHOLE,
                )
                .value
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct BuyerRows {
    pub first: usize,
    pub count: usize,
}

impl BuyerRows {
    pub fn homes(config: &Configuration) -> Self {
        Self {
            first: 0,
            count: config.first_firm as usize,
        }
    }

    pub fn firms(config: &Configuration) -> Self {
        let first = config.first_firm as usize;
        Self {
            first,
            count: config.actors as usize - first,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Estimate {
    Cost = 0,
    Wanted = 2,
    Power = 4,
    End = 6,
}

#[derive(CubeType, CubeLaunch)]
pub struct Estimates {
    words: Words,
    buyers: u32,
}

#[cube]
impl Estimates {
    fn at(&self, market: u32, row: u32, #[comptime] estimate: Estimate) -> u32 {
        (market * comptime!(Estimate::End as u32) + comptime!(estimate as u32)) * self.buyers
            + row * comptime!(TICK_WORDS as u32)
    }

    fn store(&mut self, row: u32, order: &PurchaseRequest, cost: u64) {
        let cost_at = self.at(0u32, row, comptime!(Estimate::Cost));
        let wanted_at = self.at(0u32, row, comptime!(Estimate::Wanted));
        let power_at = self.at(0u32, row, comptime!(Estimate::Power));
        self.words.set_amount(
            cost_at,
            ticks(u32::cast_from(cost), u32::cast_from(cost >> 32u64)),
        );
        self.words.set_amount(wanted_at, order.wanted);
        self.words.set_amount(
            power_at,
            select(order.search, order.purchasing_power, zero()),
        );
    }

    fn cost(&self, market: u32, row: u32) -> u64 {
        native(
            self.words
                .amount(self.at(market, row, comptime!(Estimate::Cost))),
        )
    }

    pub fn wanted(&self, row: u32) -> Ticks {
        self.words
            .amount(self.at(0u32, row, comptime!(Estimate::Wanted)))
    }

    pub fn power(&self, row: u32) -> Ticks {
        self.words
            .amount(self.at(0u32, row, comptime!(Estimate::Power)))
    }
}

pub struct Purses {
    estimates: CubeTensor,
    shares: CubeTensor,
    buyers: BuyerRows,
    rule: PurseRule,
}

impl Purses {
    pub fn earmarked(host: &EconomyHost<'_>) -> Self {
        Self {
            estimates: host.device().empty(1),
            shares: host.device().empty(1),
            buyers: BuyerRows { first: 0, count: 0 },
            rule: PurseRule::Earmarked,
        }
    }

    pub fn shared(
        host: &EconomyHost<'_>,
        spatial: &CubeTensor,
        buyers: BuyerRows,
        markets: &[EconomyParameters],
        alarms: &Alarms,
    ) -> Self {
        let device = host.device();
        let estimates = device.empty(markets.len() * buyers.count * Estimate::End as usize);
        let shares = device.empty(markets.len() * buyers.count);
        markets.iter().enumerate().for_each(|(stand, parameters)| {
            let quotes = price_source(parameters.market);
            match quotes {
                QuoteSource::Indexed => index_prices(host, spatial, parameters),
                QuoteSource::FromLedger | QuoteSource::Masked => {}
            }
            host.dispatch::<_, CostInput>(
                estimate_costs,
                Tiling::whole(ITEMS, buyers.count, device.workgroup()),
                |_| CostInputLaunch {
                    tables: host.config().tables(),
                    spatial: spatial.buffer_arg(),
                    estimates: estimates_of(&estimates, buyers, stand),
                    alarm: alarms.of(stand).buffer_arg(),
                    first_buyer: buyers.first as u32,
                    parameters: parameters.launch(),
                    quotes,
                },
            );
        });
        host.dispatch::<_, ShareInput>(
            share_purses,
            Tiling::whole(ITEMS, buyers.count, device.workgroup()),
            |_| ShareInputLaunch {
                estimates: EstimatesLaunch {
                    words: estimates.buffer_arg(),
                    buyers: buyers.count as u32,
                },
                shares: shares.buffer_arg(),
                markets: markets.len() as u32,
            },
        );
        Self {
            estimates,
            shares,
            buyers,
            rule: PurseRule::Shared,
        }
    }

    pub fn rule(&self) -> PurseRule {
        self.rule
    }

    pub fn estimates(&self, market: usize) -> EstimatesLaunch {
        estimates_of(&self.estimates, self.buyers, market)
    }

    pub fn pool<'a>(&'a self, room: &'a Room) -> Pool<'a> {
        Pool {
            shares: &self.shares,
            buyers: self.buyers.count,
            room,
        }
    }

    pub fn purse(&self, market: usize) -> PurseLaunch {
        PurseLaunch {
            rule: self.rule,
            shares: self.shares.buffer_arg(),
            first_share: (market * self.buyers.count) as u32,
            first_buyer: self.buyers.first as u32,
        }
    }
}

fn estimates_of(estimates: &CubeTensor, buyers: BuyerRows, market: usize) -> EstimatesLaunch {
    let words = buyers.count * Estimate::End as usize;
    EstimatesLaunch {
        words: word_slice(estimates, market * words, words).buffer_arg(),
        buyers: buyers.count as u32,
    }
}

fn price_source(market: MarketFlag) -> QuoteSource {
    match market {
        MarketFlag::Consumer(ConsumerMarket::Luxury) => QuoteSource::Indexed,
        _ => QuoteSource::FromLedger,
    }
}

fn index_prices(host: &EconomyHost<'_>, spatial: &CubeTensor, parameters: &EconomyParameters) {
    let device = host.device();
    let firms = BuyerRows::firms(host.config()).count;
    host.dispatch::<_, PriceInput>(
        index_luxury_prices,
        Tiling::whole(
            ITEMS,
            firms.div_ceil(QUOTE_BLOCK as usize) * device.workgroup() as usize,
            device.workgroup(),
        ),
        |_| PriceInputLaunch {
            tables: host.config().tables(),
            spatial: spatial.buffer_arg(),
            parameters: parameters.launch(),
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct PriceInput {
    tables: MarketTables,
    spatial: Words,
    parameters: EconomyParameters,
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
fn index_luxury_prices(mut books: Books, mut input: Config<PriceInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    quotes::index_offer_prices(
        &input.value.tables,
        &EconomyView::of(&books),
        &mut input.value.spatial,
        &input.value.parameters,
        &members,
    );
}

#[derive(CubeType, CubeLaunch)]
struct CostInput {
    tables: MarketTables,
    spatial: Words,
    estimates: Estimates,
    alarm: Box<[u32]>,
    first_buyer: u32,
    parameters: EconomyParameters,
    #[cube(comptime)]
    quotes: QuoteSource,
}

#[system(threads)]
#[access(reads(
    Actor::active_method,
    Actor::baking_remainder,
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cartage_payable,
    Actor::cash,
    Actor::construction_remaining,
    Actor::crop_work,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::first_input_cost,
    Actor::food_need,
    Actor::food_price,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::hours,
    Actor::household_budget,
    Actor::income_forecast,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::landlord,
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
    Firm::retail_cost,
    Firm::retail_demand,
    Firm::retail_earmarked,
    Actor::retail_margin,
    Actor::retail_open,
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
fn estimate_costs(mut books: Books, mut input: Config<CostInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.estimates.buyers {
        let buyer = input.value.first_buyer + row;
        let mut economy = EconomyView::of(&books);
        let order = PurchaseRequest::with_quotes(
            &input.value.tables,
            &mut economy,
            &input.value.spatial,
            &mut input.value.alarm,
            &input.value.parameters,
            buyer,
            comptime!(ConsumerQuotes {
                source: input.value.quotes,
                reserves: ConsumerReserves::Ledger,
                purse: PurseRule::Shared,
            }),
        );
        let mut cost = 0u64;
        if order.search {
            cost = max(
                expected_cost(
                    &input.value.tables,
                    &economy,
                    &mut input.value.alarm,
                    &input.value.parameters,
                    buyer,
                    order.wanted,
                ),
                1u64,
            );
        }
        input.value.estimates.store(row, &order, cost);
    }
}

#[cube]
fn expected_cost(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    buyer: u32,
    wanted: Ticks,
) -> u64 {
    let good = parameters.traded_good();
    if pricing::merchant(&economy.ledger, buyer) {
        earmarks::restocking_cost(
            tables,
            economy,
            control,
            buyer,
            good,
            wanted,
            earmarks::restocking_visits(parameters),
        )
    } else {
        let ledger = &economy.ledger;
        let mut cost = tables.opening_price(good - 1);
        for slot in 0..INPUT_SLOTS {
            let booked = ledger.number_at(input_cost_field(ledger.config, slot), buyer);
            if booked > 0 && ledger.number_at(input_good_field(ledger.config, slot), buyer) == good
            {
                cost = booked;
            }
        }
        native(times(wanted, cost).record(control))
    }
}

#[derive(CubeType, CubeLaunch)]
struct ShareInput {
    estimates: Estimates,
    shares: Words,
    markets: u32,
}

#[system(threads)]
fn share_purses(mut input: Config<ShareInput>, members: Members) {
    let row = members.item;
    if row < input.value.estimates.buyers {
        let mut total = 0u64;
        for market in 0..input.value.markets {
            total += input.value.estimates.cost(market, row);
        }
        let shift = select(total > comptime!(PRECISE), 20u64, 0u64);
        let whole = max(total >> shift, 1u64);
        for market in 0..input.value.markets {
            let share =
                (input.value.estimates.cost(market, row) >> shift) * u64::cast_from(WHOLE) / whole;
            input.value.shares.set(
                market * input.value.estimates.buyers + row,
                u32::cast_from(share),
            );
        }
    }
}
