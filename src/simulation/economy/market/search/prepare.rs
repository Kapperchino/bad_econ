use super::*;
use crate::domain::{enterprise::EnterpriseModel, property::ProjectStatus};
use crate::simulation::economy::market::demand::ConsumerQuotes;

#[cube]
fn bread_priority(actor: u32, count: u32, seed: u32, day: u32) -> u32 {
    let bits = max(32 - (count - 1).leading_zeros(), 1);
    let mask = u32::MAX >> (32 - bits);
    let shift = ceildiv(bits, 2);
    let key = seed ^ (day * 0x9e3779b9u32);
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

#[derive(CubeType)]
pub(super) struct PreparedBuyer {
    pub(super) job: u32,
    pub(super) candidate: u32,
}

#[cube]
impl SearchInput {
    pub(super) fn prepare_buyer(
        &mut self,
        invocation: u32,
        span: u32,
        #[comptime] round: PreparationRound,
    ) -> PreparedBuyer {
        let reserves = comptime!(self.program.options.consumer_reserves);
        if comptime!(reserves == ConsumerReserves::Capture) && invocation < self.config.actors {
            let reserve = consumption::ConsumerFoodReserve::capture(
                &Ledger::new(&self.state, &self.config),
                &self.actors.clone(),
                &mut self.control,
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
        let mut economy = EconomyView::new(&self.state, &self.actors, &self.config);
        let status_reset = comptime!(self.status_reset);
        let mut id = invocation;
        let mut searching = false;
        let mut eligible = false;
        let masks = ceildiv(self.config.actors, 32);
        if invocation < masks + ceildiv(self.config.actors, orders::COMPACTION_BLOCK) {
            self.successes[invocation as usize] = 0;
        }
        let flags = orders::success_flag(self.config.actors, 0u32);
        let cleared =
            self.config.actors + min(comptime!(orders::PREFIX_BUYERS), self.config.actors);
        let mut word = select(invocation < span, invocation, cleared);
        while word < cleared {
            self.successes[(flags + word) as usize] = 0;
            word += span;
        }
        let count = match comptime!(round) {
            PreparationRound::Selected => self.control[flags::PREPARATION_ACTORS_WORD],
            _ => self.config.actors,
        };
        if invocation < count {
            if comptime!(round == PreparationRound::Selected) {
                id = Columns::<SearchColumn>::new(&self.searches, self.config.actors)
                    .get(SearchColumn::Prepared, invocation);
            }
            if comptime!(status_reset == StatusReset::Full) {
                KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                    &mut self.scratch,
                    scratch_slot(ScratchRegion::Statuses, self.config.actors, invocation),
                );
            }
            let market = comptime!(self.parameters.market);
            if comptime!(
                matches!(market, MarketFlag::Consumer(_)) && round == PreparationRound::Capture
            ) {
                ColumnsMut::<ConsumerColumn>::new(&self.searches, self.config.actors).set(
                    ConsumerColumn::CacheSummary,
                    id,
                    0,
                );
            }
            if comptime!(matches!(
                market,
                MarketFlag::Consumer(_) | MarketFlag::Household
            )) {
                let mut demand =
                    ColumnsMut::<SearchColumn>::new(&self.searches, self.config.actors);
                demand.set(SearchColumn::WantedLow, id, 0);
                demand.set(SearchColumn::WantedHigh, id, 0);
            }
            let k = economy.actors.kind(id);
            let good = self.parameters.traded_good();
            let mut wanted = ticks(0u32, 0u32);
            let household_demand = match comptime!(self.parameters.market) {
                MarketFlag::Input(_) => {
                    let farm_inputs = (good == good_word(Good::Grain)
                        || good == good_word(Good::Flour))
                        && food::HomeKitchen::available(&economy.ledger, id)
                        && economy.ledger.number(Field::LivingMembers, id) > 0;
                    let construction = self.parameters.traded_good()
                        == good_word(Good::Construction)
                        && economy
                            .ledger
                            .code::<ProjectStatus>(id)
                            .is(ProjectStatus::Building);
                    u32::cast_from(farm_inputs || construction)
                }
                _ => u32::new(1),
            };
            let preparation = match comptime!(round) {
                PreparationRound::Selected => Code::<Preparation>::of(Preparation::Demand),
                _ => Code::<Preparation>::select(
                    household_demand == 0
                        && k.is_household()
                        && economy
                            .ledger
                            .code::<EnterpriseModel>(id)
                            .is(EnterpriseModel::Producer),
                    Code::<Preparation>::of(Preparation::Inventory),
                    Code::<Preparation>::of(Preparation::Demand),
                ),
            };
            if comptime!(round == PreparationRound::Capture) {
                eligible = preparation.is(Preparation::Demand);
            }
            match preparation.bits() {
                Preparation::DEMAND_WORD => {
                    let mut purchasing_power = economy.ledger.value(Field::Cash, id);
                    match market {
                        MarketFlag::Input(_) | MarketFlag::Consumer(_) | MarketFlag::Household => {
                            let order = PurchaseRequest::with_quotes(
                                &self.tables,
                                &mut economy,
                                &self.spatial,
                                &mut self.control,
                                &self.parameters,
                                id,
                                comptime!(ConsumerQuotes {
                                    source: self.program.options.quote_source,
                                    reserves,
                                }),
                            );
                            searching = order.search;
                            if comptime!(market == MarketFlag::Household) {
                                let slot = column_word::<BreadColumn>(
                                    BreadColumn::Priority,
                                    self.config.actors,
                                    id,
                                );
                                if comptime!(round.priority() == BreadPriority::Continue) {
                                    searching = self.searches.get(slot) != 0
                                        && !equal(order.wanted, zero())
                                        && !equal(order.purchasing_power, zero());
                                } else {
                                    self.searches.set(
                                        slot,
                                        select(
                                            searching,
                                            bread_priority(
                                                id,
                                                self.config.actors,
                                                self.config.checkout_seed,
                                                self.parameters.day,
                                            ),
                                            0,
                                        ),
                                    );
                                }
                            }
                            wanted = order.wanted;
                            purchasing_power = order.purchasing_power;
                        }
                        _ => (),
                    }

                    if comptime!(
                        round == PreparationRound::Capture
                            && matches!(
                                market,
                                MarketFlag::Input(InputMarket::Grain | InputMarket::Flour)
                            )
                    ) {
                        let traded = self.parameters.traded_good();
                        let firm = economy.ledger.number(Field::FirstInput, id) == traded
                            || economy.ledger.number(Field::SecondInput, id) == traded
                            || k.bits() == traded
                            || k.bits() == good_word(Good::Railway)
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
                            && self.config.food.income == FoodIncome::PurchasingPower
                    ) && !searching
                        && k.is_household()
                    {
                        let comfort = consumption::HeatingDemand::new(&economy.ledger, id).reserve(
                            &economy.ledger,
                            &mut self.control,
                            good,
                        );
                        let held = economy
                            .ledger
                            .stock_with_transit(good, id)
                            .record(&mut self.control);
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
                            let mut candidates = max_word();
                            if comptime!(self.program.options.local_shops == StapleShops::Indexed)
                                && k.is_household()
                            {
                                candidates = local::pickup_mask(&economy, &self.searches, id);
                            }
                            local::staple(
                                &self.tables,
                                &economy,
                                &self.spatial,
                                &mut self.control,
                                &self.parameters,
                                id,
                                wanted,
                                purchasing_power,
                                candidates,
                            )
                            .store(&mut self.proposals, id);
                        }
                        BuyerDemand::new(wanted, purchasing_power).store(
                            &mut self.searches,
                            self.config.actors,
                            id,
                        );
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
                    if comptime!(round != PreparationRound::Selected) {
                        let transit = economy
                            .ledger
                            .value_at(TRANSIT_FIELDS as u32 + good - 1, id);
                        if !equal(transit, zero()) {
                            plus(economy.ledger.value_at(good, id), transit)
                                .faults
                                .record(&mut self.control);
                        }
                    }
                }
            }
        }
        PreparedBuyer {
            job: select(searching, id, NO_ACTOR),
            candidate: select(eligible, id, NO_ACTOR),
        }
    }
}
