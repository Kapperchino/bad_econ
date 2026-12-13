use super::*;
use crate::search::index::SupplierListings;
use bad_econ_compute::parallel::bits::{pack_pair, pair_high, pair_low};

#[derive(CubeType)]
pub struct GrainSupply<'a> {
    state: Words,
    actors: ActorTable,
    config: &'a EconomyConfig,
    spatial: Words,
    listings: SupplierListings<'a>,
    appender: AppendLists<'a>,
}

#[cube]
impl<'a> GrainSupply<'a> {
    pub(crate) fn new(input: &'a MarketSearch) -> Self {
        GrainSupply::<'a> {
            state: input.state.clone(),
            actors: input.actors.clone(),
            config: &input.config,
            spatial: input.spatial.clone(),
            listings: SupplierListings::of(input),
            appender: AppendLists::of(input),
        }
    }

    pub(super) fn collect_firms(&mut self, members: &Members) {
        let member = members.item;
        let sellers = SpatialView::single_cell(&self.spatial, self.config);
        let count = sellers.seller_count();
        let mut firm = no_actor();
        let mut quote = max_word();
        if member < count {
            self.listings
                .refresh_supply(&sellers, member, good_word(Good::Grain));
            let actor = sellers.seller(member);
            let household = self.actors.kind(actor).is_household();
            firm = select(household, NO_ACTOR, member);
            quote = select(
                household,
                Ledger::new(&self.state, self.config).number(Field::GrainQuote, actor),
                max_word(),
            );
        }
        self.appender.append_item(
            comptime!(AppendList::GrainFirms),
            comptime!(AppendBlock::Group),
            member,
            count,
            firm,
            members,
        );
        self.appender.append_quote(quote, members);
    }

    pub(super) fn refresh_supply(&mut self, members: &Members) {
        let sellers = SpatialView::single_cell(&self.spatial, self.config);
        if members.item < sellers.seller_count() {
            self.listings
                .refresh_supply(&sellers, members.item, good_word(Good::Grain));
        }
    }
}

#[cube]
fn inverse_stride(length: u32, stride: u32) -> u32 {
    let mut divisor = stride;
    let mut remainder = length;
    let mut coefficient = 1i64;
    let mut previous = 0i64;
    while divisor > 0 {
        let quotient = remainder / divisor;
        let next = remainder % divisor;
        remainder = divisor;
        divisor = next;
        let next_coefficient = previous - i64::cast_from(quotient) * coefficient;
        previous = coefficient;
        coefficient = next_coefficient;
    }
    u32::cast_from(select(
        previous < 0,
        previous + i64::cast_from(length),
        previous,
    ))
}

#[derive(CubeType)]
struct RankedOffer {
    score: u64,
    rank: u32,
}

#[cube]
impl RankedOffer {
    fn none() -> Self {
        RankedOffer {
            score: u64::MAX,
            rank: u32::MAX,
        }
    }

    fn consider(&mut self, score: u64, rank: u32) {
        let better = score < self.score || (score == self.score && rank < self.rank);
        self.score = select(better, score, self.score);
        self.rank = select(better, rank, self.rank);
    }

    fn plane_best(&self) -> u32 {
        let missing = plane_min(pair_high(self.score));
        let price = plane_min(select(
            pair_high(self.score) == missing,
            pair_low(self.score),
            u32::MAX,
        ));
        plane_min(select(
            self.score == pack_pair(missing, price),
            self.rank,
            u32::MAX,
        ))
    }
}

#[derive(CubeType)]
pub(super) struct Trade {
    pub seller: u32,
    pub quantity: Ticks,
    pub trip: u32,
    pub score: Ticks,
}

#[cube]
pub(super) fn search(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    spatial: &Words,
    searches: &Words,
    cache: &Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    buyer: &MatchingBuyer,
) -> Trade {
    let config = economy.ledger.config;
    let sellers = SpatialView::single_cell(spatial, config);
    let length = max(sellers.seller_count(), 1);
    let stride = supplier_stride(&economy.actors, parameters, buyer.id, length);
    let inverse = inverse_stride(length, stride);
    let start = (parameters.settlement_rotation + buyer.id) % length;
    let mut first = Array::<u64>::new(GRAIN_MARKET_QUOTES as usize);
    #[unroll]
    for i in 0..GRAIN_MARKET_QUOTES as usize {
        first[i] = u64::MAX;
    }
    let mut partial = RankedOffer::none();
    let mut empty = RankedOffer::none();
    let count = control[GRAIN_FIRMS_WORD];
    let mut slot = UNIT_POS_PLANE;
    while slot < count {
        let member =
            Columns::<InputColumn>::new(searches, config.actors).get(InputColumn::GrainFirms, slot);
        let seller = sellers.seller(member);
        let supply = index::Supply::load(cache, member);
        if !lt(
            buyer.demand.purchasing_power,
            ticks(max(supply.quote, 1), 0),
        ) {
            let distance = economy.actors.distance(buyer.id, seller);
            let offer = buyer
                .request(seller, distance)
                .with_supply(tables, economy, control, parameters, &supply);
            if offer.empty || offer.eligible {
                let offset = (member + length - start) % length;
                let rank = u32::cast_from(
                    u64::cast_from(offset) * u64::cast_from(inverse) % u64::cast_from(length),
                );
                let score = native(offer.score);
                if offer.empty {
                    empty.consider(score, rank);
                } else if offer.score.extract(HIGH_WORD) == 0 {
                    let mut item = (u64::cast_from(rank) << 32) | score;
                    if item < first[comptime!(GRAIN_MARKET_QUOTES as usize - 1)] {
                        #[unroll]
                        for i in 0..GRAIN_MARKET_QUOTES as usize {
                            let prior = first[i];
                            first[i] = min(item, prior);
                            item = max(item, prior);
                        }
                    }
                } else {
                    partial.consider(score, rank);
                }
            }
        }
        slot += PLANE_DIM;
    }
    let mut full = u64::cast_from(-1i64);
    let mut head = 0usize;
    #[unroll]
    for _ in 0..GRAIN_MARKET_QUOTES {
        let item = first[head];
        let rank = plane_min(pair_high(item));
        if item != u64::MAX && pair_high(item) == rank {
            full = min(full, (item << 32) | u64::cast_from(rank));
            head = min(head + 1, comptime!(GRAIN_MARKET_QUOTES as usize - 1));
        }
    }
    let full_price = plane_min(pair_high(full));
    let full_rank = plane_min(select(
        pair_high(full) == full_price,
        u32::cast_from(full),
        u32::MAX,
    ));
    let partial_best = partial.plane_best();
    let empty_rank = empty.plane_best();
    let rank = select(
        full_rank != u32::MAX,
        full_rank,
        select(partial_best != u32::MAX, partial_best, empty_rank),
    );
    let mut trade = Trade {
        seller: no_actor(),
        quantity: zero(),
        trip: 0,
        score: ticks(u32::MAX, u32::MAX),
    };
    if rank != u32::MAX {
        let member = u32::cast_from(
            (u64::cast_from(start) + u64::cast_from(stride) * u64::cast_from(rank))
                % u64::cast_from(length),
        );
        let seller = sellers.seller(member);
        let supply = index::Supply::load(cache, member);
        let trip = economy.actors.distance(buyer.id, seller);
        let offer = buyer
            .request(seller, trip)
            .with_supply(tables, economy, control, parameters, &supply);
        trade.seller = seller;
        trade.quantity = offer.quantity;
        trade.trip = trip;
        if offer.eligible {
            trade.score = offer.score;
        }
    }
    trade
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
pub(super) fn collect_grain_firms(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        GrainSupply::new(&search).collect_firms(&members);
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
pub(super) fn refresh_grain_supply(
    books: Books,
    control: Control,
    input: Config<SearchInput>,
    members: Members,
) {
    let search = MarketSearch::open(books, control, input.value);
    if search.running() {
        GrainSupply::new(&search).refresh_supply(&members);
    }
}
