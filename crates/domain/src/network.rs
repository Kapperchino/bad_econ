use crate::actors::{ActorRows, AssignedRow, Position};
use crate::codes::WordCode;
use crate::commerce::{PORTFOLIO_HEADER, PORTFOLIO_WORDS, RELATIONSHIP_WORDS, TURNOVER};
use crate::enterprise::{CommercialNetworks, EnterpriseModel, EnterpriseState};
use crate::position::PositionState;
use crate::railway::Carting;
use crate::state::{ColumnIndex, Field, LayoutColumn, RetailAccount, State, StateLayout};
use crate::{Good, PerGood};
use anyhow::Result;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;

const PPM: u64 = 1_000_000;
const REGIONS: u32 = 16;
const HUB_LAG_DAYS: u32 = 30;
const MARGIN_BINS: usize = 5;

pub trait ColumnReader {
    fn column(&mut self, column: ColumnIndex, rows: Range<usize>) -> Result<Vec<u64>>;
}

pub trait PortfolioReader {
    fn portfolios(&mut self) -> Result<Vec<u32>>;
}

pub struct StateColumns<'a> {
    state: &'a State,
}

impl<'a> StateColumns<'a> {
    pub fn new(state: &'a State) -> Self {
        Self { state }
    }
}

impl ColumnReader for StateColumns<'_> {
    fn column(&mut self, column: ColumnIndex, rows: Range<usize>) -> Result<Vec<u64>> {
        Ok(rows.map(|row| self.state.get(column, row)).collect())
    }
}

impl PortfolioReader for StateColumns<'_> {
    fn portfolios(&mut self) -> Result<Vec<u32>> {
        Ok(self.state.commercial_history.clone())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub map_size: u32,
    pub search_radius: u32,
    pub shipment_speed: u32,
    pub fare: u32,
    pub first_firm: usize,
}

impl Geometry {
    pub fn freight(self, good: Good, distance: u32) -> u64 {
        Carting::carriage(
            self.fare,
            good,
            distance.div_ceil(self.shipment_speed.max(1)),
        )
    }

    fn region(self, position: Position) -> u32 {
        let side = self.map_size.max(1);
        let axis = |value: u32| (u64::from(value) * u64::from(REGIONS) / u64::from(side)) as u32;
        axis(position.y).min(REGIONS - 1) * REGIONS + axis(position.x).min(REGIONS - 1)
    }

    fn centre(self, region: u32) -> Position {
        let span = u64::from(self.map_size.max(1));
        let axis = |cell: u32| ((2 * u64::from(cell) + 1) * span / (2 * u64::from(REGIONS))) as u32;
        Position {
            x: axis(region % REGIONS),
            y: axis(region / REGIONS),
        }
    }

    fn cell(self, position: Position) -> (u32, u32) {
        let span = self.shipment_speed.max(1);
        (position.x / span, position.y / span)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    Flows,
    Structure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Maker,
    Reseller,
    Bystander,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shelf {
    pub stock: u64,
    pub ask: u64,
    pub cost: u64,
    pub orders: u64,
    pub sold: u64,
    pub sold_final: u64,
    pub position: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Firm {
    pub row: usize,
    pub position: Position,
    pub output: Option<Good>,
    pub model: EnterpriseModel,
    pub state: EnterpriseState,
    pub shelves: PerGood<Shelf>,
}

impl Firm {
    fn role(&self, good: Good) -> Role {
        match (self.model, self.output == Some(good)) {
            (EnterpriseModel::Producer, true) => Role::Maker,
            (EnterpriseModel::Producer, false) => Role::Bystander,
            (EnterpriseModel::Distributor | EnterpriseModel::Store, _) => Role::Reseller,
        }
    }

    fn offer(&self, good: Good) -> Option<u64> {
        let shelf = self.shelves[good];
        (self.state == EnterpriseState::Operating && shelf.stock > 0 && shelf.ask > 0)
            .then_some(shelf.ask)
    }

    fn reseller(&self) -> bool {
        self.model != EnterpriseModel::Producer
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Household {
    pub position: Position,
    pub members: u64,
    pub shop: Option<usize>,
    pub grain_sales: u64,
    pub grain_final: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Link {
    pub supplier: usize,
    pub buyer: usize,
    pub good: Good,
    pub last_trade: u32,
    pub volume: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    pub day: u32,
    pub firms: Vec<Firm>,
    pub households: Vec<Household>,
    pub household_stock: Option<PerGood<u64>>,
    pub links: Option<Vec<Link>>,
}

struct FirmColumns {
    model: Vec<u64>,
    state: Vec<u64>,
    price: Vec<u64>,
    replacement: Vec<u64>,
    shelves: PerGood<ShelfColumns>,
}

struct ShelfColumns {
    stock: Vec<u64>,
    quote: Vec<u64>,
    cost: Vec<u64>,
    orders: Vec<u64>,
    sold: Vec<u64>,
    sold_final: Vec<u64>,
    position: Vec<u64>,
}

impl Observation {
    pub fn read(
        reader: &mut (impl ColumnReader + PortfolioReader),
        actors: &ActorRows,
        layout: StateLayout,
        geometry: Geometry,
        day: u32,
        depth: Depth,
    ) -> Result<Self> {
        let households = 0..geometry.first_firm.min(actors.len());
        let firms = households.end..actors.len();
        let retail = |account: RetailAccount, good: Good| {
            layout.column(LayoutColumn::Retail { account, good })
        };
        let columns = FirmColumns::read(reader, firms.clone(), retail)?;
        let firm_rows = firms
            .clone()
            .enumerate()
            .map(|(index, row)| columns.firm(actors, index, row))
            .collect::<Result<Vec<_>>>()?;
        let shops = reader.column(Field::BreadShop.into(), households.clone())?;
        let members = reader.column(Field::LivingMembers.into(), households.clone())?;
        let grain_sales = reader.column(Field::GrainSales.into(), households.clone())?;
        let grain_final = reader.column(
            retail(RetailAccount::SoldFinal, Good::Grain),
            households.clone(),
        )?;
        let household_rows = households
            .clone()
            .map(|row| Household {
                position: actors.at(row).position,
                members: members[row],
                shop: AssignedRow::from(shops[row]).row(),
                grain_sales: grain_sales[row],
                grain_final: grain_final[row],
            })
            .collect();
        let (household_stock, links) = match depth {
            Depth::Flows => (None, None),
            Depth::Structure => {
                let stock = PerGood::try_from_fn(|good| {
                    reader
                        .column(Field::inventory(good).into(), households.clone())
                        .map(|stock| stock.iter().sum::<u64>())
                })?;
                let links = Link::decode(&reader.portfolios()?, geometry, day);
                (Some(stock), Some(links))
            }
        };
        Ok(Self {
            day,
            firms: firm_rows,
            households: household_rows,
            household_stock,
            links,
        })
    }
}

impl FirmColumns {
    fn read(
        reader: &mut impl ColumnReader,
        rows: Range<usize>,
        retail: impl Fn(RetailAccount, Good) -> ColumnIndex,
    ) -> Result<Self> {
        let mut field = |field: Field| reader.column(field.into(), rows.clone());
        let model = field(Field::EnterpriseModel)?;
        let state = field(Field::EnterpriseStatus)?;
        let price = field(Field::Price)?;
        let replacement = field(Field::ReplacementCost)?;
        let shelves = PerGood::try_from_fn(|good| {
            let mut account =
                |account: RetailAccount| reader.column(retail(account, good), rows.clone());
            anyhow::Ok(ShelfColumns {
                quote: account(RetailAccount::Quote)?,
                cost: account(RetailAccount::Cost)?,
                orders: account(RetailAccount::Orders)?,
                sold: account(RetailAccount::Sold)?,
                sold_final: account(RetailAccount::SoldFinal)?,
                position: account(RetailAccount::Position)?,
                stock: reader.column(Field::inventory(good).into(), rows.clone())?,
            })
        })?;
        Ok(Self {
            model,
            state,
            price,
            replacement,
            shelves,
        })
    }

    fn firm(&self, actors: &ActorRows, index: usize, row: usize) -> Result<Firm> {
        let actor = actors.at(row);
        let output = actor.kind.good();
        Ok(Firm {
            row,
            position: actor.position,
            output,
            model: EnterpriseModel::decode_wide(self.model[index])?,
            state: EnterpriseState::decode_wide(self.state[index])?,
            shelves: PerGood::from_fn(|good| {
                let columns = &self.shelves[good];
                let own = output == Some(good);
                Shelf {
                    stock: columns.stock[index],
                    ask: match own {
                        true => self.price[index],
                        false => columns.quote[index],
                    },
                    cost: match own {
                        true => self.replacement[index],
                        false => columns.cost[index],
                    },
                    orders: columns.orders[index],
                    sold: columns.sold[index],
                    sold_final: columns.sold_final[index],
                    position: columns.position[index],
                }
            }),
        })
    }
}

impl Link {
    fn decode(words: &[u32], geometry: Geometry, day: u32) -> Vec<Self> {
        let days = CommercialNetworks::RELATIONSHIP_DAYS;
        words
            .chunks_exact(PORTFOLIO_WORDS)
            .enumerate()
            .flat_map(|(firm, row)| {
                row[PORTFOLIO_HEADER..TURNOVER]
                    .chunks_exact(RELATIONSHIP_WORDS)
                    .filter_map(move |slot| {
                        let age = day.checked_sub(slot[2])?;
                        let volume = u64::from(slot[3]) | (u64::from(slot[4]) << 32);
                        let good = Good::decode(slot[0]).ok()?;
                        (age < days && volume > 0).then(|| Link {
                            supplier: slot[1] as usize,
                            buyer: geometry.first_firm + firm,
                            good,
                            last_trade: slot[2],
                            volume: volume * u64::from(days - age) / u64::from(days),
                        })
                    })
            })
            .filter(|link| link.supplier != link.buyer)
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PriceGaps {
    pub regions: u32,
    pub pairs: u64,
    pub median_excess_ppm: u64,
    pub violation_ppm: u64,
    pub slope_ppm: i64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct GoodFlow {
    pub produced: u64,
    pub resold: u64,
    pub final_made: u64,
    pub final_resold: u64,
    pub stock_makers: u64,
    pub stock_resellers: u64,
    pub stock_households: Option<u64>,
    pub unmet: u64,
    pub sellers: u32,
    pub mean_ask: u64,
    pub gaps: Option<PriceGaps>,
    pub positions: Positions,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Positions {
    pub absent: u32,
    pub trial: u32,
    pub trading: u32,
    pub liquidating: u32,
    pub holding: u32,
}

impl Positions {
    fn count(firms: &[Firm], good: Good) -> Self {
        firms
            .iter()
            .filter(|firm| firm.reseller() && firm.state != EnterpriseState::Closed)
            .map(|firm| match firm.output == Some(good) {
                true => PositionState::Trading,
                false => PositionState::of_word(firm.shelves[good].position).unwrap_or_default(),
            })
            .fold(Self::default(), |mut positions, state| {
                match state {
                    PositionState::Absent => positions.absent += 1,
                    PositionState::Trial => positions.trial += 1,
                    PositionState::Trading => positions.trading += 1,
                    PositionState::Liquidating => positions.liquidating += 1,
                    PositionState::Holding => positions.holding += 1,
                }
                positions
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Shopping {
    pub members: u64,
    pub mean_distance: u64,
    pub p90_distance: u64,
    pub reseller_ppm: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Tiers {
    pub direct: u32,
    pub one: u32,
    pub two: u32,
    pub deeper: u32,
    pub unreached: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MarginBin {
    pub sellers: u32,
    pub median_margin_ppm: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Structure {
    pub links: u64,
    pub active: u64,
    pub churn_ppm: Option<u64>,
    pub new_ppm: Option<u64>,
    pub hub_overlap_ppm: Option<u64>,
    pub degree_gini_ppm: u64,
    pub coverage_ppm: u64,
    pub tiers: PerGood<Tiers>,
    pub margins: [MarginBin; MARGIN_BINS],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NetworkSample {
    pub day: u32,
    pub goods: PerGood<GoodFlow>,
    pub shopping: Shopping,
    pub structure: Option<Structure>,
}

#[derive(Clone, Debug, Default)]
struct Window {
    start: u32,
    sold_final: BTreeMap<(usize, Good), u64>,
    sold_onward: BTreeMap<(usize, Good), u64>,
    resale: BTreeMap<usize, u64>,
}

impl Window {
    fn record(&mut self, observation: &Observation) {
        observation.firms.iter().for_each(|firm| {
            firm.shelves.iter().for_each(|(good, shelf)| {
                *self.sold_final.entry((firm.row, good)).or_default() += shelf.sold_final;
                *self.sold_onward.entry((firm.row, good)).or_default() +=
                    shelf.sold.saturating_sub(shelf.sold_final);
            });
            *self.resale.entry(firm.row).or_default() += firm
                .shelves
                .iter()
                .filter(|(good, _)| firm.role(*good) == Role::Reseller)
                .map(|(_, shelf)| shelf.sold)
                .sum::<u64>();
        });
    }
}

#[derive(Clone, Debug)]
pub struct NetworkProbe {
    every: u32,
    geometry: Geometry,
    window: Window,
    active: Option<BTreeSet<(usize, usize, Good)>>,
    hubs: VecDeque<(u32, BTreeSet<usize>)>,
}

impl NetworkProbe {
    pub fn new(every: u32, geometry: Geometry) -> Self {
        Self {
            every: every.max(1),
            geometry,
            window: Window::default(),
            active: None,
            hubs: VecDeque::new(),
        }
    }

    pub fn depth(&self, day: u32) -> Depth {
        match day % self.every {
            0 => Depth::Structure,
            _ => Depth::Flows,
        }
    }

    pub fn observe(&mut self, observation: &Observation) -> NetworkSample {
        self.window.record(observation);
        let goods = PerGood::from_fn(|good| self.flow(observation, good));
        let structure = observation
            .links
            .as_ref()
            .map(|links| self.structure(observation, links));
        NetworkSample {
            day: observation.day,
            goods,
            shopping: Self::shopping(observation),
            structure,
        }
    }

    fn flow(&self, observation: &Observation, good: Good) -> GoodFlow {
        let shelved = |role: Role, units: fn(&Shelf) -> u64| {
            observation
                .firms
                .iter()
                .filter(|firm| firm.role(good) == role)
                .map(|firm| units(&firm.shelves[good]))
                .sum::<u64>()
        };
        let grain = |value: fn(&Household) -> u64| match good {
            Good::Grain => observation.households.iter().map(value).sum(),
            _ => 0,
        };
        let offers = observation
            .firms
            .iter()
            .filter_map(|firm| firm.offer(good).map(|ask| (firm, ask)))
            .collect::<Vec<_>>();
        let offered = offers
            .iter()
            .map(|(firm, _)| firm.shelves[good].stock)
            .sum::<u64>();
        let weighted = offers
            .iter()
            .map(|(firm, ask)| u128::from(*ask) * u128::from(firm.shelves[good].stock))
            .sum::<u128>();
        GoodFlow {
            produced: shelved(Role::Maker, |shelf| shelf.sold)
                + grain(|household| household.grain_sales),
            resold: shelved(Role::Reseller, |shelf| shelf.sold),
            final_made: shelved(Role::Maker, |shelf| shelf.sold_final)
                + grain(|household| household.grain_final),
            final_resold: shelved(Role::Reseller, |shelf| shelf.sold_final),
            stock_makers: shelved(Role::Maker, |shelf| shelf.stock),
            stock_resellers: shelved(Role::Reseller, |shelf| shelf.stock),
            stock_households: observation.household_stock.map(|stock| stock[good]),
            unmet: shelved(Role::Reseller, |shelf| {
                shelf.orders.saturating_sub(shelf.sold)
            }),
            sellers: offers.len() as u32,
            mean_ask: (weighted / u128::from(offered.max(1))) as u64,
            gaps: self.gaps(good, &offers),
            positions: Positions::count(&observation.firms, good),
        }
    }

    fn gaps(&self, good: Good, offers: &[(&Firm, u64)]) -> Option<PriceGaps> {
        let asks = offers
            .iter()
            .fold(BTreeMap::new(), |mut asks, (firm, ask)| {
                asks.entry(self.geometry.region(firm.position))
                    .and_modify(|best: &mut u64| *best = (*best).min(*ask))
                    .or_insert(*ask);
                asks
            });
        let regions = asks.iter().collect::<Vec<_>>();
        let pairs = regions
            .iter()
            .enumerate()
            .flat_map(|(index, first)| {
                regions[index + 1..]
                    .iter()
                    .map(move |second| (*first, *second))
            })
            .filter_map(|((from, low), (to, high))| {
                let distance = self
                    .geometry
                    .centre(*from)
                    .distance(self.geometry.centre(*to));
                (distance <= self.geometry.search_radius).then(|| {
                    (
                        self.geometry.freight(good, distance).max(1),
                        low.abs_diff(*high),
                    )
                })
            })
            .collect::<Vec<_>>();
        (!pairs.is_empty()).then(|| {
            let count = pairs.len() as u64;
            let mut excess = pairs
                .iter()
                .map(|(freight, gap)| gap.saturating_sub(*freight) * PPM / freight)
                .collect::<Vec<_>>();
            excess.sort_unstable();
            let violations = pairs.iter().filter(|(freight, gap)| gap > freight).count() as u64;
            let mean = |values: &dyn Fn(&(u64, u64)) -> u64| {
                pairs
                    .iter()
                    .map(|pair| i128::from(values(pair)))
                    .sum::<i128>()
                    / i128::from(count)
            };
            let freight_mean = mean(&|(freight, _)| *freight);
            let gap_mean = mean(&|(_, gap)| *gap);
            let (covariance, variance) =
                pairs
                    .iter()
                    .fold((0i128, 0i128), |(cov, var), (freight, gap)| {
                        let spread = i128::from(*freight) - freight_mean;
                        (
                            cov + spread * (i128::from(*gap) - gap_mean),
                            var + spread * spread,
                        )
                    });
            PriceGaps {
                regions: regions.len() as u32,
                pairs: count,
                median_excess_ppm: excess[excess.len() / 2],
                violation_ppm: violations * PPM / count,
                slope_ppm: (covariance * i128::from(PPM) / variance.max(1)) as i64,
            }
        })
    }

    fn shopping(observation: &Observation) -> Shopping {
        let firms = observation
            .firms
            .iter()
            .map(|firm| (firm.row, firm))
            .collect::<BTreeMap<_, _>>();
        let mut trips = observation
            .households
            .iter()
            .filter(|household| household.members > 0)
            .filter_map(|household| {
                let shop = firms.get(&household.shop?)?;
                Some((
                    household.position.distance(shop.position),
                    household.members,
                    shop.reseller(),
                ))
            })
            .collect::<Vec<_>>();
        trips.sort_unstable();
        let members = trips.iter().map(|(_, members, _)| members).sum::<u64>();
        let travelled = trips
            .iter()
            .map(|(distance, members, _)| u64::from(*distance) * members)
            .sum::<u64>();
        let resellers = trips
            .iter()
            .filter(|(_, _, reseller)| *reseller)
            .map(|(_, members, _)| members)
            .sum::<u64>();
        let threshold = members * 9 / 10;
        let p90 = trips
            .iter()
            .scan(0u64, |seen, (distance, members, _)| {
                *seen += members;
                Some((*seen, *distance))
            })
            .find(|(seen, _)| *seen >= threshold.max(1))
            .map_or(0, |(_, distance)| u64::from(distance));
        Shopping {
            members,
            mean_distance: travelled / members.max(1),
            p90_distance: p90,
            reseller_ppm: resellers * PPM / members.max(1),
        }
    }

    fn structure(&mut self, observation: &Observation, links: &[Link]) -> Structure {
        let window = std::mem::replace(
            &mut self.window,
            Window {
                start: observation.day + 1,
                ..Window::default()
            },
        );
        let active = links
            .iter()
            .filter(|link| link.last_trade >= window.start)
            .map(|link| (link.buyer, link.supplier, link.good))
            .collect::<BTreeSet<_>>();
        let previous = self.active.replace(active.clone());
        let churn_ppm = previous
            .as_ref()
            .filter(|previous| !previous.is_empty())
            .map(|previous| {
                PPM - active.intersection(previous).count() as u64 * PPM / previous.len() as u64
            });
        let new_ppm = previous
            .as_ref()
            .filter(|_| !active.is_empty())
            .map(|previous| active.difference(previous).count() as u64 * PPM / active.len() as u64);
        let hubs = Self::hubs(&window);
        let hub_overlap_ppm = self
            .hubs
            .iter()
            .rev()
            .find(|(day, _)| day + HUB_LAG_DAYS <= observation.day)
            .map(|(_, earlier)| jaccard(earlier, &hubs));
        self.hubs.push_back((observation.day, hubs));
        let horizon = observation.day.saturating_sub(2 * HUB_LAG_DAYS);
        self.hubs.retain(|(day, _)| *day >= horizon);
        Structure {
            links: links.len() as u64,
            active: active.len() as u64,
            churn_ppm,
            new_ppm,
            hub_overlap_ppm,
            degree_gini_ppm: degree_gini(links),
            coverage_ppm: coverage(&window, links),
            tiers: PerGood::from_fn(|good| {
                tiers(observation, &window, links, good, self.geometry.first_firm)
            }),
            margins: self.margins(observation),
        }
    }

    fn hubs(window: &Window) -> BTreeSet<usize> {
        let mut ranked = window
            .resale
            .iter()
            .filter(|(_, units)| **units > 0)
            .map(|(row, units)| (std::cmp::Reverse(*units), *row))
            .collect::<Vec<_>>();
        ranked.sort_unstable();
        let top = ranked.len().div_ceil(100);
        ranked.into_iter().take(top).map(|(_, row)| row).collect()
    }

    fn margins(&self, observation: &Observation) -> [MarginBin; MARGIN_BINS] {
        let mut bins: [Vec<i64>; MARGIN_BINS] = Default::default();
        Good::ALL.into_iter().for_each(|good| {
            let sellers = observation
                .firms
                .iter()
                .filter(|firm| firm.offer(good).is_some())
                .collect::<Vec<_>>();
            let grid = sellers.iter().fold(BTreeMap::new(), |mut grid, firm| {
                grid.entry(self.geometry.cell(firm.position))
                    .or_insert_with(Vec::new)
                    .push(*firm);
                grid
            });
            sellers
                .iter()
                .filter(|firm| firm.role(good) == Role::Reseller && firm.shelves[good].cost > 0)
                .for_each(|firm| {
                    let (x, y) = self.geometry.cell(firm.position);
                    let rivals = (x.saturating_sub(1)..=x + 1)
                        .flat_map(|cx| (y.saturating_sub(1)..=y + 1).map(move |cy| (cx, cy)))
                        .filter_map(|cell| grid.get(&cell))
                        .flatten()
                        .filter(|rival| {
                            rival.row != firm.row
                                && rival.position.distance(firm.position)
                                    <= self.geometry.shipment_speed
                        })
                        .count();
                    let shelf = firm.shelves[good];
                    let margin = (i128::from(shelf.ask) - i128::from(shelf.cost)) * i128::from(PPM)
                        / i128::from(shelf.cost);
                    bins[margin_bin(rivals)].push(margin as i64);
                });
        });
        bins.map(|mut margins| {
            margins.sort_unstable();
            MarginBin {
                sellers: margins.len() as u32,
                median_margin_ppm: margins.get(margins.len() / 2).copied().unwrap_or(0),
            }
        })
    }
}

fn margin_bin(rivals: usize) -> usize {
    match rivals {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        _ => 4,
    }
}

fn jaccard(first: &BTreeSet<usize>, second: &BTreeSet<usize>) -> u64 {
    let union = first.union(second).count() as u64;
    first.intersection(second).count() as u64 * PPM / union.max(1)
}

fn degree_gini(links: &[Link]) -> u64 {
    let buyers = links.iter().fold(BTreeMap::new(), |mut buyers, link| {
        buyers
            .entry(link.supplier)
            .or_insert_with(BTreeSet::new)
            .insert(link.buyer);
        buyers
    });
    let mut degrees = buyers
        .values()
        .map(|set| set.len() as u64)
        .collect::<Vec<_>>();
    degrees.sort_unstable();
    let count = degrees.len() as u128;
    let total = degrees
        .iter()
        .map(|degree| u128::from(*degree))
        .sum::<u128>();
    let ranked = degrees
        .iter()
        .enumerate()
        .map(|(index, degree)| (index as u128 + 1) * u128::from(*degree))
        .sum::<u128>();
    let scale = u128::from(PPM);
    (2 * ranked * scale / (count * total).max(1)).saturating_sub((count + 1) * scale / count.max(1))
        as u64
}

fn coverage(window: &Window, links: &[Link]) -> u64 {
    let linked = links
        .iter()
        .filter(|link| link.last_trade >= window.start)
        .map(|link| (link.supplier, link.good))
        .collect::<BTreeSet<_>>();
    let sellers = window
        .sold_onward
        .iter()
        .filter(|(_, units)| **units > 0)
        .map(|(key, _)| *key)
        .collect::<Vec<_>>();
    let covered = sellers.iter().filter(|key| linked.contains(key)).count() as u64;
    covered * PPM / (sellers.len() as u64).max(1)
}

fn tiers(
    observation: &Observation,
    window: &Window,
    links: &[Link],
    good: Good,
    first_firm: usize,
) -> Tiers {
    let suppliers =
        links
            .iter()
            .filter(|link| link.good == good)
            .fold(BTreeMap::new(), |mut edges, link| {
                edges
                    .entry(link.supplier)
                    .or_insert_with(Vec::new)
                    .push(link.buyer);
                edges
            });
    let makers = observation
        .firms
        .iter()
        .filter(|firm| firm.role(good) == Role::Maker)
        .map(|firm| firm.row)
        .chain(suppliers.keys().copied().filter(|row| *row < first_firm))
        .collect::<BTreeSet<_>>();
    let mut depth = makers
        .iter()
        .map(|row| (*row, 0u32))
        .collect::<BTreeMap<_, _>>();
    let mut frontier = makers.into_iter().collect::<VecDeque<_>>();
    while let Some(row) = frontier.pop_front() {
        let next = depth[&row] + 1;
        suppliers.get(&row).into_iter().flatten().for_each(|buyer| {
            depth.entry(*buyer).or_insert_with(|| {
                frontier.push_back(*buyer);
                next
            });
        });
    }
    window
        .sold_final
        .iter()
        .filter(|((_, sold_good), units)| *sold_good == good && **units > 0)
        .fold(Tiers::default(), |mut tiers, ((row, _), _)| {
            match depth.get(row) {
                Some(0) => tiers.direct += 1,
                Some(1) => tiers.one += 1,
                Some(2) => tiers.two += 1,
                Some(_) => tiers.deeper += 1,
                None => tiers.unreached += 1,
            }
            tiers
        })
}
