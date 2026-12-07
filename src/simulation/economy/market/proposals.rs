use super::demand::FoodSearchResult;
use crate::domain::enterprise::EstateStatus;
use crate::simulation::economy::*;
use crate::simulation::storage::codes::code_word;

#[derive(CubeType)]
pub(in crate::simulation::economy) struct MarketProposal {
    pub peer: u32,
    pub quantity: Ticks,
    pub trip: u32,
}

#[cube]
impl MarketProposal {
    pub fn input_score(
        &self,
        tables: &MarketTables,
        economy: &EconomyView<'_>,
        parameters: &EconomyParameters,
        buyer: u32,
        wanted: Ticks,
    ) -> Ticks {
        let config = economy.ledger.config;
        let mut quote = pricing::posted_price(economy, self.peer, parameters.traded_good());
        if !economy.actors.kind(buyer).is_household() {
            let request = railway::DeliveryRequest::new(economy, buyer, self.peer, self.trip);
            let shipment = cartage::TransportQuote::new(economy, &request);
            quote = shipment.buyer_price(quote) + shipment.route.days * config.delivery_penalty;
        }
        let mut expected = self.quantity;
        let mut price = ticks(quote, 0);
        if search::exchange::commercial_input(config, tables, parameters, buyer) {
            let risk = search::exchange::congestion::risk(config, tables, buyer, self.peer);
            expected = search::exchange::congestion::expected(expected, risk);
            price = search::exchange::congestion::risk_price(price, risk);
        }
        search::supply_score(economy, parameters, buyer, wanted, expected, price)
    }

    pub fn payment(
        economy: &EconomyView<'_>,
        control: &mut [u32],
        id: u32,
        #[comptime] market: MarketFlag,
    ) -> Self {
        let config = economy.ledger.config;
        let mut quantity = zero();
        let recipient = match comptime!(market) {
            MarketFlag::Payroll => {
                quantity = economy.ledger.value(Field::Due, id);
                economy.ledger.number(Field::Employer, id) - 1
            }
            MarketFlag::Distribution => {
                let kind = economy.actors.kind(id);
                if !kind.is_household() {
                    let cash_reserve = select(
                        kind.bits() == good_word(Good::Housing),
                        zero(),
                        ticks(config.reserve_low, config.reserve_high),
                    );
                    let reserve = maximum(
                        cash_reserve,
                        economy.ledger.value(Field::OperatingReserve, id),
                    );
                    let surplus = positive(economy.ledger.value(Field::Cash, id), reserve);
                    quantity =
                        ratio(surplus, config.distribution_rate, POLICY_SCALE).record(control);
                }
                economy.actors.owner(id)
            }
            _ => no_actor(),
        };
        MarketProposal {
            peer: select(equal(quantity, zero()), NO_ACTOR, recipient),
            quantity,
            trip: 0,
        }
    }

    pub fn store(&self, proposals: &mut Words, actor: u32) {
        let base = actor as usize * ProposalLayout::WORDS;
        proposals.set((base + ProposalLayout::ACTOR) as u32, self.peer);
        proposals.set(
            (base + ProposalLayout::QUANTITY_LOW) as u32,
            self.quantity.extract(LOW_WORD),
        );
        proposals.set(
            (base + ProposalLayout::QUANTITY_HIGH) as u32,
            self.quantity.extract(HIGH_WORD),
        );
        proposals.set((base + ProposalLayout::DISTANCE) as u32, self.trip);
    }
}

#[derive(CubeType)]
struct Candidate {
    seller: u32,
    quantity: Ticks,
    trip: u32,
    score: Ticks,
}

#[cube]
impl Candidate {
    fn none() -> Candidate {
        Candidate {
            seller: no_actor(),
            quantity: zero(),
            trip: 0u32,
            score: ticks(u32::MAX, u32::MAX),
        }
    }

    fn adopt(&mut self, other: &Candidate) {
        self.seller = other.seller;
        self.quantity = other.quantity;
        self.trip = other.trip;
    }
}

#[allow(
    clippy::collapsible_match,
    reason = "CubeCL uses explicit runtime branches"
)]
#[cube]
pub(in crate::simulation::economy) fn propose(
    tables: &mut MarketTables,
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    proposals: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    invocation: u32,
    #[comptime] labor_round: employment::LaborRound,
    members: &Members,
) -> u32 {
    let config = economy.ledger.config;
    let mut chosen = Candidate::none();
    if invocation < config.actors {
        let market = comptime!(parameters.market);
        let mut id = invocation;
        if comptime!(market == MarketFlag::Household && parameters.discovery.indexed()) {
            id = QueryTiles::new(spatial, config).member(invocation);
        }
        let mut search = false;
        let good = parameters.traded_good();
        let mut wanted = ticks(0u32, 0u32);
        let mut seen_supply = false;
        let mut empty = Candidate::none();
        let mut missing_supply = false;
        let knowledge = search::ShopKnowledge::in_market(&economy.ledger, parameters, id);
        let mut known = Candidate::none();
        let mut purchasing_power = economy.ledger.value(Field::Cash, id);
        match market {
            MarketFlag::Labor => {
                let labor = employment::LaborSearch::new(
                    tables,
                    &*economy,
                    control,
                    parameters,
                    id,
                    comptime!(labor_round),
                );
                chosen.seller = labor.peer;
                chosen.quantity = labor.quantity;
                chosen.trip = labor.trip;
                search = labor.vacancies;
            }
            MarketFlag::Input(_) | MarketFlag::Consumer(_) | MarketFlag::Household => {
                let order = PurchaseRequest::new(
                    tables,
                    economy,
                    spatial,
                    control,
                    parameters,
                    id,
                    comptime!(pricing::QuoteSource::FromLedger),
                );
                search = order.search;
                wanted = order.wanted;
                purchasing_power = order.purchasing_power;
            }
            MarketFlag::Payroll | MarketFlag::Distribution => {
                let payment = MarketProposal::payment(&*economy, control, id, comptime!(market));
                chosen.seller = payment.peer;
                chosen.quantity = payment.quantity;
                if comptime!(market == MarketFlag::Distribution) && chosen.seller != NO_ACTOR {
                    let estate = economy.ledger.number(Field::EstateSettled, chosen.seller);
                    if estate == code_word::<EstateStatus>(EstateStatus::Unclaimed) {
                        chosen.seller = comptime!(NO_ACTOR);
                    }
                }
            }
        }

        if comptime!(labor_round != employment::LaborRound::Retained) && search {
            let columns = search::SearchAxis::around(economy.actors.x(id), config);
            let rows = search::SearchAxis::around(economy.actors.y(id), config);
            let side = config.spatial_side;
            let sellers = SpatialView::new(spatial, config);
            chosen.score = ticks(u32::MAX, u32::MAX);
            if comptime!(market == MarketFlag::Labor) {
                chosen.score = ticks(0u32, 0u32);
            }
            let mut considered = 0u32;
            let supplier_limit = parameters.supplier_limit();
            let mut y = rows.first;
            if comptime!(matches!(market, MarketFlag::Input(_))) {
                let mut local = search::local::staple(
                    tables,
                    &*economy,
                    spatial,
                    control,
                    parameters,
                    id,
                    wanted,
                    purchasing_power,
                    u32::MAX,
                );
                if local.peer != NO_ACTOR {
                    if economy.actors.kind(id).is_household()
                        || pricing::distributor(&economy.ledger, id)
                    {
                        chosen.score = local.input_score(tables, &*economy, parameters, id, wanted);
                    } else {
                        y = side;
                    }
                }
                let complete = search::wholesale::consider(
                    tables,
                    &*economy,
                    control,
                    parameters,
                    id,
                    wanted,
                    purchasing_power,
                    &mut local,
                    &mut chosen.score,
                    comptime!(search::wholesale::RegionSearch::Buyer),
                    members,
                );
                if complete {
                    y = side;
                }
                chosen.seller = local.peer;
                chosen.quantity = local.quantity;
                chosen.trip = local.trip;
            }
            while y <= rows.last && considered < supplier_limit {
                let mut x = columns.first;
                while x <= columns.last && considered < supplier_limit {
                    let cell = y * side + x;
                    let begin = search::supplier_start(&*economy, spatial, parameters, cell);
                    let mut j = begin;
                    let end = sellers.cell_end(cell);
                    let length = end - begin;
                    let limit = begin + search::supplier_samples(config, parameters, length);
                    let stride = search::supplier_stride(&economy.actors, parameters, id, length);
                    let scan = search::CellScan {
                        begin,
                        end,
                        limit,
                        length,
                        stride,
                    };
                    let mut cursor = (parameters.settlement_rotation + id) % max(length, 1);
                    if columns.distance_to(x) + rows.distance_to(y) > config.search_radius {
                        j = end;
                    }
                    while j < limit && considered < supplier_limit {
                        let previous = j;
                        let rotated = scan.rotated(cursor);
                        let mut skipped = 0u32;
                        if parameters.traded_good() == good_word(Good::Bread)
                            && comptime!(parameters.discovery.indexed())
                            && stride == 1
                        {
                            let block = rotated / DISCOVERY_BLOCK;
                            let quote = sellers.discovery_quote(block);
                            let cash = purchasing_power;
                            if lt(cash, ticks(quote, 0)) {
                                skipped = scan.block_tail(
                                    rotated,
                                    block,
                                    j,
                                    DISCOVERY_BLOCK,
                                    search::SkipBound::End,
                                );
                            }
                            let mut offset = 0;
                            while offset < skipped && !seen_supply {
                                let seller = sellers.seller(rotated + offset);
                                seen_supply = economy.actors.distance(id, seller)
                                    <= config.search_radius
                                    && household_production::offers(
                                        tables, &*economy, seller, good,
                                    );
                                offset += 1;
                            }
                        }
                        if skipped == 0 {
                            let firm = sellers.seller(rotated);
                            let dist = economy.actors.distance(id, firm);
                            let posted = pricing::posted_price(&*economy, firm, good);
                            let mut accessible = dist <= config.search_radius;
                            if comptime!(matches!(market, MarketFlag::Input(_))) {
                                accessible = accessible
                                    && search::input_counterparty(
                                        tables, &*economy, parameters, id, firm, posted, dist,
                                    );
                            }
                            if accessible {
                                let mut days = 0u32;
                                let mut quote = posted;
                                let mut budget_price = posted;
                                if !market_is_purchase_for_household(
                                    &economy.actors,
                                    id,
                                    comptime!(market),
                                ) && comptime!(!matches!(
                                    market,
                                    MarketFlag::Labor
                                        | MarketFlag::Input(InputMarket::Construction)
                                )) {
                                    let request =
                                        railway::DeliveryRequest::new(&*economy, id, firm, dist);
                                    let shipment =
                                        cartage::TransportQuote::new(&*economy, &request);
                                    days = shipment.route.days;
                                    quote = shipment.buyer_price(posted);
                                    budget_price = shipment.budget_price(posted);
                                }
                                let mut inspect = true;
                                if comptime!(market != MarketFlag::Labor) {
                                    let cash = purchasing_power;
                                    inspect = !lt(cash, ticks(max(budget_price, 1), 0))
                                        && (!household_production::offers(
                                            tables, &*economy, firm, good,
                                        ) || pricing::FirmPricing::new(firm, good)
                                            .offers_delivery(
                                                tables, control, &*economy, id, dist, posted,
                                            ));
                                    if !inspect {
                                        seen_supply = seen_supply
                                            || household_production::offers(
                                                tables, &*economy, firm, good,
                                            );
                                    }
                                }
                                if inspect {
                                    let mut eligible = accessible;

                                    let mut score =
                                        ticks(quote + days * config.delivery_penalty, 0u32);
                                    let amount = if comptime!(market == MarketFlag::Labor) {
                                        let offer =
                                            search::OfferRequest::labor(&*economy, id, firm)
                                                .evaluate(tables, &*economy, control, parameters);
                                        eligible = offer.eligible;
                                        score = offer.score;
                                        offer.quantity
                                    } else {
                                        eligible = eligible
                                            && search::accepts_input_quote(
                                                &*economy, control, parameters, id, quote,
                                            );
                                        let affordable = minimum(
                                            wanted,
                                            divide(purchasing_power, max(budget_price, 1u32)),
                                        );
                                        let offered = household_production::offers(
                                            tables, &*economy, firm, good,
                                        );
                                        seen_supply = seen_supply || (eligible && offered);
                                        let known_producer =
                                            !economy.actors.kind(firm).is_household()
                                                && (economy.actors.kind(firm).output() == good
                                                    || pricing::merchant(&economy.ledger, firm));
                                        if eligible
                                            && firm != id
                                            && known_producer
                                            && !offered
                                            && quote > 0
                                            && !equal(affordable, zero())
                                            && lt(score, empty.score)
                                        {
                                            empty.seller = firm;
                                            empty.quantity = affordable;
                                            empty.trip = dist;
                                            empty.score = score;
                                        }
                                        let amount = minimum(
                                            minimum(
                                                wanted,
                                                positive(
                                                    economy.ledger.value_at(
                                                        household_production::trade_stock_field(
                                                            good,
                                                        ),
                                                        firm,
                                                    ),
                                                    household_production::reserve(
                                                        tables, &*economy, firm, good,
                                                    ),
                                                ),
                                            ),
                                            divide(purchasing_power, max(budget_price, 1u32)),
                                        );
                                        eligible = eligible
                                            && firm != id
                                            && household_production::offers(
                                                tables, &*economy, firm, good,
                                            )
                                            && quote > 0u32
                                            && !equal(amount, ticks(0u32, 0u32));
                                        score = search::supply_score(
                                            &*economy, parameters, id, wanted, amount, score,
                                        );
                                        amount
                                    };
                                    let mut improves = lt(score, chosen.score);
                                    if comptime!(market == MarketFlag::Labor) {
                                        improves = lt(chosen.score, score);
                                    }
                                    improves = improves || chosen.seller == NO_ACTOR;
                                    considered += u32::cast_from(
                                        eligible
                                            && (comptime!(!matches!(market, MarketFlag::Input(_)))
                                                || score.extract(HIGH_WORD) == 0),
                                    );
                                    if eligible && improves {
                                        chosen.seller = firm;
                                        chosen.quantity = amount;
                                        chosen.trip = dist;
                                        chosen.score = score;
                                    }
                                    if comptime!(market == MarketFlag::Household)
                                        && eligible
                                        && knowledge.knows(firm)
                                        && (known.seller == NO_ACTOR || lt(score, known.score))
                                    {
                                        known.seller = firm;
                                        known.quantity = amount;
                                        known.trip = dist;
                                        known.score = score;
                                    }
                                }
                            }
                            j += 1;
                        }
                        j += skipped;
                        scan.advance(
                            &mut cursor,
                            j - previous,
                            comptime!(search::CursorWrap::Modulo),
                        );
                    }
                    x += 1;
                }
                y += 1;
            }
        }
        if comptime!(market == MarketFlag::Household) && known.seller != NO_ACTOR {
            chosen.adopt(&known);
        }
        if chosen.seller == NO_ACTOR && empty.seller != NO_ACTOR {
            chosen.adopt(&empty);
            missing_supply = true;
        }
        if comptime!(market == MarketFlag::Household) {
            let cash = economy.ledger.value(Field::Cash, id);
            let result = FoodSearchResult {
                seller: chosen.seller,
                seen_supply,
                used_fallback: missing_supply,
            };
            result.record(&mut economy.ledger, id, wanted, cash);
        }
        MarketProposal {
            peer: chosen.seller,
            quantity: chosen.quantity,
            trip: chosen.trip,
        }
        .store(proposals, id);
    }
    chosen.seller
}
