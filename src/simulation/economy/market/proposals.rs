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
            score: zero(),
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn propose(
    tables: &mut MarketTables,
    economy: &mut EconomyView<'_>,
    spatial: &Words,
    proposals: &mut Words,
    control: &mut [u32],
    parameters: &EconomyParameters,
    id: u32,
    #[comptime] labor_round: employment::LaborRound,
) -> u32 {
    let config = economy.ledger.config;
    let mut chosen = Candidate::none();
    if id < config.actors {
        let market = comptime!(parameters.market);
        let mut search = false;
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
            _ => (),
        }
        if comptime!(labor_round != employment::LaborRound::Retained) && search {
            let columns = search::SearchAxis::around(economy.actors.x(id), config);
            let rows = search::SearchAxis::around(economy.actors.y(id), config);
            let side = config.spatial_side;
            let sellers = SpatialView::new(spatial, config);
            let mut considered = 0u32;
            let supplier_limit = parameters.supplier_limit();
            let mut y = rows.first;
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
                        let firm = sellers.seller(scan.rotated(cursor));
                        let dist = economy.actors.distance(id, firm);
                        if dist <= config.search_radius {
                            let offer = search::OfferRequest::labor(&*economy, id, firm)
                                .evaluate(tables, &*economy, control, parameters);
                            considered += u32::cast_from(offer.eligible);
                            if offer.eligible
                                && (lt(chosen.score, offer.score) || chosen.seller == NO_ACTOR)
                            {
                                chosen.seller = firm;
                                chosen.quantity = offer.quantity;
                                chosen.trip = dist;
                                chosen.score = offer.score;
                            }
                        }
                        j += 1;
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
        MarketProposal {
            peer: chosen.seller,
            quantity: chosen.quantity,
            trip: chosen.trip,
        }
        .store(proposals, id);
    }
    chosen.seller
}
