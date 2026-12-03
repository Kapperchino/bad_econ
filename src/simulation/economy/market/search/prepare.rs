use super::*;

#[cube]
fn bread_priority(actor: u32, count: u32, seed: u32, day: u32) -> u32 {
    let bits = max(32 - (count - 1).leading_zeros(), 1);
    let mask = u32::MAX >> (32 - bits);
    let shift = ceildiv(bits, 2);
    let key = seed ^ day * 0x9e3779b9u32;
    let mut rank = actor;
    let mut drawing = true;
    while drawing {
        rank = (rank + key) & mask;
        rank = ((rank ^ (rank >> shift)) * 0x85ebca6bu32) & mask;
        rank = ((rank ^ (rank >> shift)) + (key >> 16)) & mask;
        rank = ((rank ^ (rank >> shift)) * 0xc2b2ae35u32) & mask;
        rank ^= rank >> shift;
        drawing = rank >= count;
    }
    rank + 1
}

#[cube]
impl SearchInput {
    pub(super) fn prepare_buyer(&mut self, invocation: u32) {
        let round = comptime!(match self.program.stage {
            SearchStage::PrepareCandidates => PreparationRound::Capture,
            SearchStage::PrepareSelected => PreparationRound::Selected,
            _ => PreparationRound::First,
        });
        let reserves = comptime!(self.program.consumer_reserves);
        if comptime!(reserves == ConsumerReserves::Capture) && invocation < self.config.actors {
            let reserve = consumption::ConsumerFoodReserve::capture(
                &Ledger::new(&mut self.state, &self.config),
                &ActorTable::new(&self.actors),
                &self.control,
                invocation,
                self.parameters.day,
            );
            consumption::ConsumerFoodReserve::store(
                &mut self.config.market_table,
                self.config.actors,
                invocation,
                reserve,
            );
        }
        let mut view = EconomyView::new(&mut self.state, &self.actors, &self.config);
        let economy = &mut view;
        let parameters = &self.parameters;
        let spatial: &[u32] = &self.spatial;
        let proposals: &mut [u32] = &mut self.proposals;
        let searches: &mut [u32] = &mut self.searches;
        let successes: &[Atomic<u32>] = &self.successes;
        let scratch: &mut [u32] = &mut self.scratch;
        let control: &[Atomic<u32>] = &self.control;
        let status_reset = comptime!(self.status_reset);
        let config = economy.ledger.config;
        let mut id = invocation;
        let mut searching = false;
        let mut eligible = false;
        let masks = ceildiv(config.actors, 32);
        if invocation < masks + ceildiv(config.actors, orders::COMPACTION_BLOCK) {
            successes[invocation as usize].store(0);
        }
        let count = match comptime!(round) {
            PreparationRound::Selected => control[orders::PREPARATION_ACTORS_WORD].load(),
            _ => config.actors,
        };
        if invocation < count {
            if comptime!(round == PreparationRound::Selected) {
                id = Columns::<SearchColumn>::new(&*searches, config.actors)
                    .get(SearchColumn::Prepared, invocation);
            }
            if comptime!(status_reset == StatusReset::Full) {
                KernelEventStatus::new(comptime!(EventStatus::Inactive))
                    .store(scratch, 4 * config.actors + invocation);
            }
            let market = comptime!(parameters.market);
            if comptime!(
                matches!(market, MarketFlag::Consumer(_)) && round == PreparationRound::Capture
            ) {
                ColumnsMut::<ConsumerColumn>::new(searches, config.actors).set(
                    ConsumerColumn::CacheSummary,
                    id,
                    0,
                );
            }
            if comptime!(matches!(
                market,
                MarketFlag::Consumer(_) | MarketFlag::Household
            )) {
                let mut demand = ColumnsMut::<SearchColumn>::new(searches, config.actors);
                demand.set(SearchColumn::WantedLow, id, 0);
                demand.set(SearchColumn::WantedHigh, id, 0);
            }
            let k = economy.actors.kind(id);
            let mut chosen = no_actor();
            let mut quantity = ticks(0u32, 0u32);
            let mut trip = 0u32;
            let good = parameters.traded_good();
            let mut wanted = ticks(0u32, 0u32);
            let household_demand = match comptime!(parameters.market) {
                MarketFlag::Input(_) => {
                    let farm_inputs = (good == comptime!(Good::Grain as u32)
                        || good == comptime!(Good::Flour as u32))
                        && food::HomeKitchen::available(&economy.ledger, id)
                        && economy.ledger.number(Field::LivingMembers, id) > 0;
                    let construction = parameters.traded_good() == Good::Construction as u32
                        && economy.ledger.number(Field::ProjectStatus, id)
                            == comptime!(crate::domain::property::ProjectStatus::Building as u32);
                    u32::cast_from(farm_inputs || construction)
                }
                _ => u32::new(1),
            };
            let preparation = match comptime!(round) {
                PreparationRound::Selected => {
                    u32::new(comptime!(i64::from(Preparation::Demand as u32)))
                }
                _ => select(
                    household_demand == 0
                        && k.is_household()
                        && economy.ledger.number(Field::EnterpriseModel, id) == 0,
                    comptime!(Preparation::Inventory as u32),
                    comptime!(Preparation::Demand as u32),
                ),
            };
            if comptime!(round == PreparationRound::Capture) {
                eligible = preparation == comptime!(Preparation::Demand as u32);
            }
            match preparation {
                0 => {
                    let mut purchasing_power = economy.ledger.value(Field::Cash, id);
                    match market {
                        MarketFlag::Labor => {
                            let labor = employment::LaborSearch::new(
                                &*economy,
                                control,
                                parameters,
                                id,
                                comptime!(employment::LaborRound::FromClock),
                            );
                            chosen = labor.peer;
                            quantity = labor.quantity;
                            trip = labor.trip;
                            searching = labor.vacancies;
                        }
                        MarketFlag::Input(_) | MarketFlag::Consumer(_) | MarketFlag::Household => {
                            let order = PurchaseRequest::with_reserves(
                                economy,
                                spatial,
                                control,
                                parameters,
                                id,
                                comptime!(self.program.quote_source),
                                comptime!(reserves),
                            );
                            searching = order.search;
                            if comptime!(market == MarketFlag::Household) {
                                let slot = column_word::<BreadColumn>(
                                    BreadColumn::Priority,
                                    config.actors,
                                    id,
                                ) as usize;
                                if comptime!(matches!(
                                    self.program.stage,
                                    SearchStage::ContinueBreadOrders | SearchStage::PrepareSelected
                                )) {
                                    searching = searches[slot] != 0
                                        && !equal(order.wanted, zero())
                                        && !equal(order.purchasing_power, zero());
                                } else {
                                    searches[slot] = select(
                                        searching,
                                        bread_priority(
                                            id,
                                            config.actors,
                                            config.checkout_seed,
                                            parameters.day,
                                        ),
                                        0,
                                    );
                                }
                            }
                            wanted = order.wanted;
                            purchasing_power = order.purchasing_power;
                        }
                        MarketFlag::Payroll | MarketFlag::Distribution => {
                            let payment =
                                MarketProposal::payment(&*economy, control, id, comptime!(market));
                            chosen = payment.peer;
                            quantity = payment.quantity;
                        }
                    }

                    if comptime!(
                        round == PreparationRound::Capture
                            && matches!(
                                market,
                                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour)
                            )
                    ) {
                        let traded = parameters.traded_good();
                        let firm = economy.ledger.number(Field::FirstInput, id) == traded
                            || economy.ledger.number(Field::SecondInput, id) == traded
                            || k.output() == traded
                            || k.output() == comptime!(Good::Railway as u32)
                            || pricing::merchant(&economy.ledger, id);
                        eligible = select(k.is_household(), searching, firm);
                    }
                    if comptime!(
                        round == PreparationRound::Capture && market == MarketFlag::Household
                    ) {
                        eligible = searching || pricing::shop(&economy.ledger, id);
                    }
                    if comptime!(
                        round == PreparationRound::Capture
                            && matches!(market, MarketFlag::Consumer(_))
                    ) {
                        eligible = searching;
                    }
                    if comptime!(
                        round == PreparationRound::Capture
                            && matches!(market, MarketFlag::Consumer(ConsumerMarket::Fuel))
                            && config.food_income
                                == crate::domain::food::FoodIncome::PurchasingPower
                    ) && !searching
                        && k.is_household()
                    {
                        let comfort = consumption::HeatingDemand::new(&economy.ledger, id).reserve(
                            &economy.ledger,
                            control,
                            good,
                        );
                        let held = economy.ledger.stock_with_transit(good, id).record(control);
                        eligible = economy.ledger.number(Field::LivingMembers, id) > 0
                            && !lt(
                                economy.ledger.value(Field::Bread, id),
                                ticks(food::HouseholdRation::new(&economy.ledger, id).minimum(), 0),
                            )
                            && !equal(purchasing_power, zero())
                            && lt(held, comfort);
                    }
                    if searching {
                        if comptime!(matches!(market, MarketFlag::Input(_))) {
                            let mut candidates = u32::new(comptime!(u32::MAX as i64));
                            if comptime!(self.program.local_shops == Feature::Enabled)
                                && k.is_household()
                            {
                                candidates = local::pickup_mask(&*economy, &*searches, id);
                            }
                            local::staple(
                                &*economy,
                                spatial,
                                control,
                                parameters,
                                id,
                                wanted,
                                purchasing_power,
                                candidates,
                            )
                            .store(proposals, id);
                        }
                        BuyerDemand {
                            wanted,
                            purchasing_power,
                        }
                        .store(searches, config.actors, id);
                    }
                    if comptime!(market == MarketFlag::Household) {
                        let result = FoodSearchResult {
                            seller: NO_ACTOR,
                            seen_supply: false,
                            used_fallback: false,
                        };
                        result.record(&mut economy.ledger, id, wanted, purchasing_power);
                    }
                }
                _ => {
                    if comptime!(matches!(
                        round,
                        PreparationRound::First | PreparationRound::Capture
                    )) {
                        let transit = economy
                            .ledger
                            .value_at(TRANSIT_FIELDS as u32 + good - 1, id);
                        if !equal(transit, zero()) {
                            plus(economy.ledger.value_at(good, id), transit)
                                .faults
                                .record(control);
                        }
                    }
                }
            }
            if comptime!(matches!(
                market,
                MarketFlag::Labor | MarketFlag::Payroll | MarketFlag::Distribution
            )) {
                MarketProposal {
                    peer: chosen,
                    quantity,
                    trip,
                }
                .store(proposals, id);
            }
        }
        let mut packed = u32::cast_from(searching);
        if comptime!(round == PreparationRound::Capture) {
            packed |= u32::cast_from(eligible) << 16;
        }
        let prefix = parallel::scan_prefix(packed, comptime!(parameters.scan));
        let mut searching_total = prefix.total;
        let mut searching_prefix = prefix.inclusive;
        if comptime!(round == PreparationRound::Capture) {
            searching_total &= 0xffff;
            searching_prefix &= 0xffff;
        }
        let mut base = Shared::<u32>::new();
        let mut eligible_base = Shared::<u32>::new();
        if UNIT_POS == 0 {
            *base = match searching_total {
                0 => 0u32,
                _ => control[SEARCHES_WORD].fetch_add(searching_total),
            };
            if comptime!(round == PreparationRound::Capture) {
                let total = prefix.total >> 16;
                *eligible_base = match total {
                    0 => 0u32,
                    _ => control[orders::PREPARATION_ACTORS_WORD].fetch_add(total),
                };
            }
        }
        sync_cube();
        if searching {
            ColumnsMut::<SearchColumn>::new(searches, config.actors).set(
                SearchColumn::Jobs,
                *base + searching_prefix - 1,
                id,
            );
        }
        if comptime!(round == PreparationRound::Capture) && eligible {
            ColumnsMut::<SearchColumn>::new(searches, config.actors).set(
                SearchColumn::Prepared,
                *eligible_base + (prefix.inclusive >> 16) - 1,
                id,
            );
        }
    }
}
