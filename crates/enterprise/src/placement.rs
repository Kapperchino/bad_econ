use anyhow::Result;
use bad_econ_domain::codes::WordCode;
use bad_econ_domain::network::ColumnReader;
use bad_econ_domain::{
    ActorKind, ActorRows, Field, Good, LayoutColumn, Position, RetailAccount, Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_world::registry::request::{RequestKind, RequestWord};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarketQuery {
    Unneeded,
    Merchants(BTreeSet<Good>),
}

impl MarketQuery {
    pub fn of(state: &State, requests: &[RequestWord]) -> Self {
        let merchants = requests
            .iter()
            .filter_map(|request| match request.kind() {
                Some(RequestKind::DistributorEntry) => Some(
                    request
                        .checked_target()
                        .and_then(|source| state.actors.get(source))
                        .and_then(|actor| actor.kind.good()),
                ),
                Some(RequestKind::StoreEntry) => Some(None),
                _ => None,
            })
            .collect::<Vec<_>>();
        match merchants.is_empty() {
            true => Self::Unneeded,
            false => Self::Merchants(merchants.into_iter().flatten().collect()),
        }
    }
}

struct MarketFirm {
    position: Position,
    kind: ActorKind,
    model: EnterpriseModel,
    margin: u64,
    needs: BTreeMap<Good, u64>,
}

struct InputColumns {
    good: Vec<u64>,
    ticks: Vec<u64>,
}

struct FirmColumns {
    status: Vec<u64>,
    model: Vec<u64>,
    margin: Vec<u64>,
    demand: Vec<u64>,
    output: Vec<u64>,
    inputs: [InputColumns; 2],
    shelves: BTreeMap<Good, Vec<u64>>,
}

impl FirmColumns {
    fn read(
        reader: &mut impl ColumnReader,
        scenario: &Scenario,
        rows: std::ops::Range<usize>,
        goods: &BTreeSet<Good>,
    ) -> Result<Self> {
        let mut field = |field: Field| reader.column(field.into(), rows.clone());
        let status = field(Field::EnterpriseStatus)?;
        let model = field(Field::EnterpriseModel)?;
        let margin = field(Field::RetailMargin)?;
        let demand = field(Field::Demand)?;
        let output = field(Field::BasicOutputTicks)?;
        let first = InputColumns {
            good: field(Field::BasicFirstInput)?,
            ticks: field(Field::BasicFirstInputTicks)?,
        };
        let second = InputColumns {
            good: field(Field::BasicSecondInput)?,
            ticks: field(Field::BasicSecondInputTicks)?,
        };
        let shelves = goods
            .iter()
            .map(|&good| {
                let column = scenario.layout().column(LayoutColumn::Retail {
                    account: RetailAccount::Demand,
                    good,
                });
                Ok((good, reader.column(column, rows.clone())?))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(Self {
            status,
            model,
            margin,
            demand,
            output,
            inputs: [first, second],
            shelves,
        })
    }

    fn operating(&self, index: usize) -> bool {
        self.status[index] == EnterpriseState::Operating as u64
    }

    fn need(&self, index: usize, model: EnterpriseModel, good: Good) -> u64 {
        match model {
            EnterpriseModel::Store => self.shelves[&good][index],
            EnterpriseModel::Producer => {
                self.inputs
                    .iter()
                    .filter(|input| input.good[index] == u64::from(good.word()))
                    .map(|input| input.ticks[index])
                    .sum::<u64>()
                    * self.demand[index]
                    / self.output[index].max(1)
            }
            _ => 0,
        }
    }

    fn firm(&self, actors: &ActorRows, index: usize, row: usize) -> MarketFirm {
        let model = EnterpriseModel::decode_wide(self.model[index]).unwrap_or_default();
        MarketFirm {
            position: actors.at(row).position,
            kind: actors.kind(row),
            model,
            margin: self.margin[index],
            needs: self
                .shelves
                .keys()
                .map(|&good| (good, self.need(index, model, good)))
                .filter(|&(_, need)| need > 0)
                .collect(),
        }
    }
}

pub struct MerchantMarkets {
    firms: Vec<MarketFirm>,
}

impl MerchantMarkets {
    pub fn read(
        reader: &mut impl ColumnReader,
        actors: &ActorRows,
        scenario: &Scenario,
        query: &MarketQuery,
    ) -> Result<Self> {
        match query {
            MarketQuery::Unneeded => Ok(Self { firms: Vec::new() }),
            MarketQuery::Merchants(goods) => {
                let rows = actors.firm_indices().next().unwrap_or(actors.len())..actors.len();
                let columns = FirmColumns::read(reader, scenario, rows.clone(), goods)?;
                Ok(Self {
                    firms: rows
                        .enumerate()
                        .filter(|&(index, row)| actors.is_firm(row) && columns.operating(index))
                        .map(|(index, row)| columns.firm(actors, index, row))
                        .collect(),
                })
            }
        }
    }
}

pub(crate) struct MerchantMarket<'a> {
    markets: &'a MerchantMarkets,
    radius: u32,
    good: Good,
    model: EnterpriseModel,
}

impl<'a> MerchantMarket<'a> {
    pub(crate) fn new(
        markets: &'a MerchantMarkets,
        scenario: &Scenario,
        good: Good,
        model: EnterpriseModel,
    ) -> Self {
        Self {
            markets,
            radius: scenario.config().search_radius,
            good,
            model,
        }
    }

    fn reach(&self, from: Position, to: Position) -> bool {
        from.distance(to) <= self.radius
    }

    fn rivals(&self) -> Vec<&'a MarketFirm> {
        self.markets
            .firms
            .iter()
            .filter(|firm| firm.kind == ActorKind::Firm(self.good) && firm.model == self.model)
            .collect()
    }

    pub(crate) fn site(&self, origin: Position) -> Position {
        let rivals = self.rivals();
        self.markets
            .firms
            .iter()
            .filter_map(|buyer| Some((buyer.position, *buyer.needs.get(&self.good)?)))
            .filter(|&(position, _)| self.reach(origin, position))
            .map(|(position, need)| {
                let competition = rivals
                    .iter()
                    .filter(|rival| self.reach(position, rival.position))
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
            .filter(|rival| self.reach(position, rival.position))
            .map(|rival| rival.margin)
            .collect::<Vec<_>>();
        match margins.len() {
            0 => fallback,
            count => margins.iter().sum::<u64>() / count as u64,
        }
    }
}
