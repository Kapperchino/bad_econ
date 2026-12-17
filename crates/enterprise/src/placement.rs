use bad_econ_domain::codes::WordCode;
use bad_econ_domain::{
    ActorKind, Field, Good, LayoutColumn, Position, RetailAccount, Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
};

pub(crate) struct MerchantMarket<'a> {
    state: &'a State,
    scenario: &'a Scenario,
    good: Good,
    model: EnterpriseModel,
}

impl<'a> MerchantMarket<'a> {
    pub(crate) fn new(
        state: &'a State,
        scenario: &'a Scenario,
        good: Good,
        model: EnterpriseModel,
    ) -> Self {
        Self {
            state,
            scenario,
            good,
            model,
        }
    }

    fn reach(&self, from: Position, to: Position) -> bool {
        from.distance(to) <= self.scenario.config().search_radius
    }

    fn operating(&self, firm: usize) -> bool {
        self.state.get(Field::EnterpriseStatus, firm) == EnterpriseState::Operating as u64
    }

    fn rivals(&self) -> Vec<(Position, u64)> {
        self.state
            .actors
            .firm_indices()
            .filter(|&firm| {
                self.state.actors.kind(firm) == ActorKind::Firm(self.good)
                    && EnterpriseModel::at(self.state, firm) == self.model
                    && self.operating(firm)
            })
            .map(|firm| {
                (
                    self.state.actors.at(firm).position,
                    self.state.get(Field::RetailMargin, firm),
                )
            })
            .collect()
    }

    fn need(&self, firm: usize) -> u64 {
        let good = u64::from(self.good.word());
        let state = self.state;
        match EnterpriseModel::at(state, firm) {
            EnterpriseModel::Store => state.get(
                self.scenario.layout().column(LayoutColumn::Retail {
                    account: RetailAccount::Demand,
                    good: self.good,
                }),
                firm,
            ),
            EnterpriseModel::Producer => {
                [
                    (Field::BasicFirstInput, Field::BasicFirstInputTicks),
                    (Field::BasicSecondInput, Field::BasicSecondInputTicks),
                ]
                .into_iter()
                .filter(|&(input, _)| state.get(input, firm) == good)
                .map(|(_, ticks)| state.get(ticks, firm))
                .sum::<u64>()
                    * state.get(Field::Demand, firm)
                    / state.get(Field::BasicOutputTicks, firm).max(1)
            }
            _ => 0,
        }
    }

    pub(crate) fn site(&self, source: usize) -> Position {
        let origin = self.state.actors.at(source).position;
        let rivals = self.rivals();
        self.state
            .actors
            .firm_indices()
            .filter(|&buyer| self.operating(buyer))
            .map(|buyer| (self.state.actors.at(buyer).position, self.need(buyer)))
            .filter(|&(position, need)| need > 0 && self.reach(origin, position))
            .map(|(position, need)| {
                let competition = rivals
                    .iter()
                    .filter(|(rival, _)| self.reach(position, *rival))
                    .count() as u64;
                (
                    need / (competition + 1),
                    std::cmp::Reverse(origin.distance(position)),
                    position,
                )
            })
            .max_by_key(|&(score, nearness, position)| (score, nearness, position.x, position.y))
            .map_or(origin, |(_, _, position)| position)
    }

    pub(crate) fn going_margin(&self, position: Position, fallback: u64) -> u64 {
        let margins = self
            .rivals()
            .into_iter()
            .filter(|(rival, _)| self.reach(position, *rival))
            .map(|(_, margin)| margin)
            .collect::<Vec<_>>();
        match margins.len() {
            0 => fallback,
            count => margins.iter().sum::<u64>() / count as u64,
        }
    }
}
