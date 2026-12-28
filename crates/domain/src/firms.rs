use super::{
    Economy, Experiment, Good, Identity, Position, ScenarioConfig, ScenarioFeature,
    arithmetic::{DrawKey, DrawPurpose},
    clusters::{self, Cluster, Site, Trade},
    codes::WordCode,
    employment::InitialSettlement,
    enterprise::{Ambition, EnterpriseModel, MerchantSite},
    groups::Home,
    resources::ResourceGeography,
    scenario::{generated_firm_identity, generated_good},
};
use bad_econ_words::attributes::{Member, Traits, attributes, grouped};
use std::collections::{BTreeMap, BTreeSet};

attributes! {
    pub enum Calling {
        Trade: Strict,
        Model: Strict,
        District: Fine,
        Station: Fine,
        Town: Fine,
        Site: Fine,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Firm {
    pub good: Good,
    pub model: EnterpriseModel,
}

impl Firm {
    fn sells(self, good: Good) -> bool {
        self.model.is_merchant() && self.good == good
    }

    fn uses(self, good: Good) -> bool {
        !self.model.is_merchant() && self.good.inputs().contains(&Some(good))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FirmGroup {
    pub first: usize,
    pub firms: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Holding {
    ambition: Ambition,
    business: Option<(u32, u32)>,
    row: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Influence {
    Hub,
    Middleman,
    Maker,
    Supplier,
}

impl Influence {
    fn of(firm: Firm, config: &ScenarioConfig) -> Self {
        match (firm.model, firm.good) {
            (EnterpriseModel::Producer, good)
                if good.is_crop()
                    && config.version.supports(ScenarioFeature::SeasonalProducers) =>
            {
                Self::Middleman
            }
            (EnterpriseModel::Store, _)
            | (EnterpriseModel::Producer, Good::Construction | Good::Housing | Good::Railway) => {
                Self::Hub
            }
            (EnterpriseModel::Distributor, Good::Grain) => Self::Supplier,
            (EnterpriseModel::Distributor, Good::Flour | Good::Bread)
            | (
                EnterpriseModel::Producer,
                Good::Linen | Good::Clothes | Good::LuxuryClothes | Good::Wood | Good::Glass,
            ) => Self::Maker,
            (EnterpriseModel::Distributor, _)
            | (
                EnterpriseModel::Producer,
                Good::Furniture | Good::LuxuryFurniture | Good::Grain | Good::Cloth,
            ) => Self::Middleman,
            (EnterpriseModel::Producer, _) => Self::Supplier,
        }
    }

    const fn weight(self) -> u64 {
        match self {
            Self::Hub => 16,
            Self::Middleman => 7,
            Self::Maker => 2,
            Self::Supplier => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Village {
    firm: usize,
    end: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Firms {
    firms: Vec<Firm>,
    beside: BTreeMap<usize, usize>,
    groups: Vec<FirmGroup>,
    holders: Vec<u32>,
    leaders: Vec<usize>,
    villages: Vec<Village>,
}

impl Firms {
    pub fn generated(config: &ScenarioConfig, resources: &ResourceGeography) -> Self {
        let goods = (0..config.model_firms() as usize)
            .map(|firm| generated_good(config, firm))
            .collect::<Vec<_>>();
        Self::placed(config, resources, opening_firms(config, &goods))
    }

    pub fn configured(
        config: &ScenarioConfig,
        resources: &ResourceGeography,
        merchants: &BTreeMap<Identity, MerchantSite>,
    ) -> Self {
        match config.firm_target() < config.model_firms() {
            true => Self::generated(config, resources),
            false => {
                let stores = config
                    .stores
                    .iter()
                    .map(|site| site.firm)
                    .collect::<BTreeSet<_>>();
                let firms = (0..config.model_firms() as usize)
                    .map(|firm| {
                        let identity = generated_firm_identity(config, firm);
                        Firm {
                            good: generated_good(config, firm),
                            model: match (merchants.get(&identity), stores.contains(&identity)) {
                                (None, _) => EnterpriseModel::Producer,
                                (Some(_), true) => EnterpriseModel::Store,
                                (Some(_), false) => EnterpriseModel::Distributor,
                            },
                        }
                    })
                    .collect();
                Self::placed(config, resources, firms)
            }
        }
    }

    fn placed(config: &ScenarioConfig, resources: &ResourceGeography, firms: Vec<Firm>) -> Self {
        let alone = Self {
            beside: neighbours(config, &firms),
            groups: (0..firms.len())
                .map(|first| FirmGroup {
                    first,
                    firms: config.establishments(first),
                })
                .collect(),
            holders: (0..firms.len() as u32).collect(),
            leaders: Vec::new(),
            villages: Vec::new(),
            firms,
        };
        match config.firm_target() < config.model_firms() {
            true => match config.version.supports(ScenarioFeature::FirmsByDistance) {
                true => alone.near_each_other(config, resources),
                false => alone.together(config, resources),
            },
            false => alone,
        }
        .led(config)
        .settled(config)
    }

    fn together(self, config: &ScenarioConfig, resources: &ResourceGeography) -> Self {
        let mut members = self
            .firms
            .iter()
            .enumerate()
            .map(|(order, &firm)| Member {
                traits: traits(
                    firm,
                    Home {
                        position: self.position(config, resources, order),
                        map_size: config.map_size,
                    },
                ),
                order: order as u32,
                count: config.establishments(order),
            })
            .collect::<Vec<_>>();
        let most = config.most_model_firms_together() as usize;
        let mut groups = grouped(&mut members, config.firm_target() as usize)
            .into_iter()
            .flat_map(|group| group.chunks(most))
            .collect::<Vec<_>>();
        groups.sort_unstable_by_key(|group| first_of(group));
        let holders = groups.iter().zip(0..).fold(
            vec![0; self.firms.len()],
            |mut holders, (group, holder)| {
                group
                    .iter()
                    .for_each(|member| holders[member.order as usize] = holder);
                holders
            },
        );
        Self {
            groups: groups
                .into_iter()
                .map(|group| FirmGroup {
                    first: first_of(group),
                    firms: group.iter().map(|member| member.count).sum(),
                })
                .collect(),
            holders,
            ..self
        }
    }

    fn near_each_other(self, config: &ScenarioConfig, resources: &ResourceGeography) -> Self {
        let trades = (0..self.firms.len()).fold(
            BTreeMap::<(u32, u32), BTreeMap<Ambition, Vec<Site>>>::new(),
            |mut trades, order| {
                let Firm { good, model } = self.firms[order];
                trades
                    .entry((good as u32, model.word()))
                    .or_default()
                    .entry(self.ambition(config, order))
                    .or_default()
                    .push(Site {
                        order: order as u32,
                        count: config.establishments(order),
                        position: self.position(config, resources, order),
                    });
                trades
            },
        );
        let target = config.firm_target() as usize;
        let most = config.most_model_firms_together() as usize;
        let trades = trades
            .into_values()
            .map(|classes| classes.into_values().collect::<Vec<_>>());
        let mut rows = match config.version.supports(ScenarioFeature::FirmsByInfluence) {
            true => clusters::split_by_influence(
                trades
                    .map(|classes| Trade {
                        influence: Influence::of(self.firms[classes[0][0].order as usize], config)
                            .weight(),
                        classes: classes
                            .into_iter()
                            .map(|sites| Cluster::new(sites, Cluster::COMPANY))
                            .collect(),
                    })
                    .collect(),
                target,
                2 * most,
            ),
            false => clusters::split_to(
                trades
                    .map(|classes| Cluster::new(classes.concat(), 0))
                    .collect(),
                target,
                most,
            ),
        };
        rows.sort_unstable_by_key(Cluster::first);
        let mut holders = vec![0; self.firms.len()];
        rows.iter().zip(0..).for_each(|(row, holder)| {
            row.sites()
                .iter()
                .for_each(|site| holders[site.order as usize] = holder);
        });
        Self {
            groups: rows
                .iter()
                .map(|row| FirmGroup {
                    first: row.first() as usize,
                    firms: row.sites().iter().map(|site| site.count).sum(),
                })
                .collect(),
            holders,
            ..self
        }
    }

    fn led(self, config: &ScenarioConfig) -> Self {
        let sharing = match config.owner_groups() {
            Some(owners) if config.version.supports(ScenarioFeature::FirmsByDistance) => {
                self.groups.len().div_ceil(owners)
            }
            _ => 1,
        };
        let mut rows = self
            .groups
            .iter()
            .enumerate()
            .filter(|_| sharing > 1)
            .map(|(row, group)| Holding {
                ambition: self.ambition(config, group.first),
                business: self.business(config, group.first),
                row,
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        let leaders = rows
            .chunk_by(|own, other| own.ambition == other.ambition)
            .flat_map(|alike| alike.chunks(sharing))
            .fold(vec![0; rows.len()], |mut leaders, held| {
                let leading = self.groups[held[0].row].first;
                held.iter()
                    .for_each(|holding| leaders[holding.row] = leading);
                leaders
            });
        Self { leaders, ..self }
    }

    fn business(&self, config: &ScenarioConfig, firm: usize) -> Option<(u32, u32)> {
        let Firm { good, model } = self.firms[firm];
        config
            .version
            .supports(ScenarioFeature::OwnersByTrade)
            .then(|| (model.word(), good as u32))
    }

    fn ambition(&self, config: &ScenarioConfig, firm: usize) -> Ambition {
        match config.version.supports(ScenarioFeature::FirmsByAmbition) {
            true => config.expansion.ambition(
                config.seed,
                Identity(self.owner_alone(config, firm) as u64 + 1),
            ),
            false => Ambition::Settled,
        }
    }

    pub fn leader(&self, firm: usize) -> usize {
        self.holder(firm)
            .and_then(|holder| self.leaders.get(holder))
            .copied()
            .unwrap_or(firm)
    }

    fn owner_alone(&self, config: &ScenarioConfig, firm: usize) -> usize {
        let people = config.population_size() as usize;
        let apart = match config.owner_groups() {
            Some(_) if config.version.supports(ScenarioFeature::FirmsByDistance) => {
                (people / self.firms.len().max(1)).max(1)
            }
            _ => 1,
        };
        firm * apart % people
    }

    pub fn owner(&self, config: &ScenarioConfig, firm: usize) -> usize {
        self.owner_alone(config, self.leader(firm))
    }

    fn settled(self, config: &ScenarioConfig) -> Self {
        let weight =
            |group: &FirmGroup| match config.version.supports(ScenarioFeature::FirmAttributes) {
                true => group.firms.into(),
                false => 1,
            };
        let villages = match grain_dealers(config) {
            GrainTrade::Villages => self
                .groups
                .iter()
                .filter(|group| self.firms[group.first].sells(Good::Grain))
                .scan(0u64, |end, group| {
                    *end += weight(group);
                    Some(Village {
                        firm: group.first,
                        end: *end,
                    })
                })
                .collect(),
            GrainTrade::Farms => Vec::new(),
        };
        Self { villages, ..self }
    }

    pub fn groups(&self) -> &[FirmGroup] {
        &self.groups
    }

    pub fn firm(&self, firm: usize) -> Firm {
        self.firms[firm]
    }

    pub fn len(&self) -> usize {
        self.firms.len()
    }

    pub fn holder(&self, firm: usize) -> Option<usize> {
        self.holders.get(firm).map(|&holder| holder as usize)
    }

    pub fn village(&self, draw: u64) -> Option<usize> {
        self.villages
            .last()
            .map(|last| draw % last.end)
            .map(|place| {
                self.villages[self
                    .villages
                    .partition_point(|village| village.end <= place)]
                .firm
            })
    }

    pub fn position(
        &self,
        config: &ScenarioConfig,
        resources: &ResourceGeography,
        firm: usize,
    ) -> Position {
        let identity = generated_firm_identity(config, firm);
        let open_site = || opening_position(config, identity);
        let Firm { good, model } = self.firms[firm];
        match (self.beside.get(&firm), model.is_merchant(), good) {
            (Some(&site), _, _) => self.position(config, resources, site),
            (None, true, Good::Grain) if grain_dealers(config) == GrainTrade::Villages => {
                resources.place(Good::Grain, identity, config, open_site())
            }
            (None, true, _) => open_site(),
            (None, false, _) => resources.place(good, identity, config, open_site()),
        }
    }
}

fn first_of(group: &[Member<Calling>]) -> usize {
    group
        .iter()
        .map(|member| member.order as usize)
        .min()
        .expect("a group has a firm")
}

fn traits(firm: Firm, home: Home) -> Traits<Calling> {
    Traits::of(|attribute| match attribute {
        Calling::Trade => firm.good as u64,
        Calling::Model => u64::from(firm.model.word()),
        Calling::District => home.district(),
        Calling::Station => home.station(),
        Calling::Town => home.town(),
        Calling::Site => home.exact(),
    })
}

pub(super) fn opening_position(config: &ScenarioConfig, identity: Identity) -> Position {
    match config.experiment {
        Experiment::Concentrated => Position {
            x: config.map_size / 2,
            y: config.map_size / 2,
        },
        _ => {
            let draw = DrawKey::opening(config.seed, identity, DrawPurpose::ActorPosition).draw();
            Position {
                x: draw as u32 % config.map_size,
                y: (draw >> 32) as u32 % config.map_size,
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrainTrade {
    Villages,
    Farms,
}

fn grain_dealers(config: &ScenarioConfig) -> GrainTrade {
    match (
        config.version.supports(ScenarioFeature::GrainDealers),
        config.economy,
        &config.population,
    ) {
        (true, Economy::Industrial, None) => GrainTrade::Villages,
        _ => GrainTrade::Farms,
    }
}

fn opening_firms(config: &ScenarioConfig, goods: &[Good]) -> Vec<Firm> {
    let farm_spacing = InitialSettlement::new(config).commercial_farm_spacing();
    let export_houses = Good::produced()
        .filter(|good| good.exported_per_mille() > 0)
        .filter_map(|good| export_house(goods, good))
        .collect::<Vec<_>>();
    goods
        .iter()
        .enumerate()
        .scan(0usize, |farms, (firm, &good)| {
            let model = match good {
                Good::Bread if firm.is_multiple_of(3) => EnterpriseModel::Store,
                Good::Bread if firm % 6 == 1 => EnterpriseModel::Distributor,
                Good::Grain if !farms.is_multiple_of(farm_spacing) => EnterpriseModel::Distributor,
                Good::Bread | Good::Grain | Good::Construction | Good::Housing | Good::Railway => {
                    EnterpriseModel::Producer
                }
                _ if ordinary_dealer(firm) || export_houses.contains(&firm) => {
                    EnterpriseModel::Distributor
                }
                _ => EnterpriseModel::Producer,
            };
            *farms += usize::from(good == Good::Grain);
            Some(Firm { good, model })
        })
        .collect()
}

fn ordinary_dealer(firm: usize) -> bool {
    firm >= Good::produced().count() && firm % 6 == 1
}

fn export_house(goods: &[Good], good: Good) -> Option<usize> {
    let firms = goods
        .iter()
        .enumerate()
        .skip(Good::produced().count())
        .filter(|&(_, &other)| other == good)
        .map(|(firm, _)| firm)
        .collect::<Vec<_>>();
    match firms.iter().copied().any(ordinary_dealer) {
        true => None,
        false => firms.last().copied(),
    }
}

fn neighbours(config: &ScenarioConfig, firms: &[Firm]) -> BTreeMap<usize, usize> {
    let trade = |good| {
        firms
            .iter()
            .enumerate()
            .filter(move |(_, firm)| firm.good == good)
            .map(|(firm, _)| firm)
    };
    let beside_farms = match grain_dealers(config) {
        GrainTrade::Villages => trade(Good::Flour)
            .zip(trade(Good::Grain))
            .filter(|&(mill, _)| !firms[mill].model.is_merchant())
            .chain(trade(Good::Bread).zip(trade(Good::Grain)))
            .collect(),
        GrainTrade::Farms => Vec::new(),
    };
    dealer_sites(config, firms)
        .into_iter()
        .chain(beside_farms)
        .collect()
}

fn dealer_sites(config: &ScenarioConfig, firms: &[Firm]) -> BTreeMap<usize, usize> {
    let chosen = |wanted: &dyn Fn(Firm) -> bool| {
        firms
            .iter()
            .enumerate()
            .filter(|&(_, &firm)| wanted(firm))
            .map(|(firm, _)| firm)
            .collect::<Vec<_>>()
    };
    match (config.economy, &config.population) {
        (Economy::Industrial, None) => {
            let stores = chosen(&|firm| firm.model == EnterpriseModel::Store);
            Good::ALL
                .into_iter()
                .filter(|good| !matches!(good, Good::Grain | Good::Bread))
                .flat_map(|good| {
                    let dealers = chosen(&|firm| {
                        firm.good == good && firm.model == EnterpriseModel::Distributor
                    });
                    let users = chosen(&|firm| firm.uses(good));
                    let buyers = match users.is_empty() {
                        true => stores.clone(),
                        false => users,
                    };
                    let placed = dealers.len();
                    dealers
                        .into_iter()
                        .enumerate()
                        .filter(|_| !buyers.is_empty())
                        .map(|(rank, dealer)| (dealer, buyers[rank * buyers.len() / placed]))
                        .collect::<Vec<_>>()
                })
                .collect()
        }
        _ => BTreeMap::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ActorKind, Detail, GroupTarget, Scenario};
    use anyhow::Result;

    const PEOPLE: u32 = 3_000_000;

    fn world(firms: GroupTarget) -> Result<Scenario> {
        let detail = Detail {
            firms,
            ..Detail::from(GroupTarget::at_least_one(20_000))
        };
        Scenario::for_people(PEOPLE, detail, Economy::Industrial, 7, Experiment::Baseline)
    }

    fn placed(scenario: &Scenario) -> Result<Firms> {
        let config = scenario.config();
        Ok(Firms::generated(config, &ResourceGeography::new(config)?))
    }

    #[test]
    fn big_companies_stand_alone_while_small_firms_share_rows_with_their_trade() -> Result<()> {
        let scenario = world(GroupTarget::at_least_one(4_000))?;
        let firms = placed(&scenario)?;
        assert_eq!(firms.len(), 30_000);
        assert_eq!(scenario.firm_rows(), firms.groups().len());
        assert!((3_600..=4_400).contains(&scenario.firm_rows()));
        assert_eq!(
            firms.groups().iter().map(|group| group.firms).sum::<u32>(),
            30_000
        );
        (0..firms.len()).for_each(|firm| {
            let holder = firms.holder(firm).expect("a firm has a row");
            let first = firms.groups()[holder].first;
            assert_eq!(firms.firm(first), firms.firm(firm));
        });
        let crowding = |good| {
            let rows = firms
                .groups()
                .iter()
                .filter(|group| firms.firm(group.first).good == good)
                .filter(|group| !firms.firm(group.first).model.is_merchant());
            let (rows, firms) = rows.fold((0, 0), |(rows, firms), group| {
                (rows + 1, firms + group.firms)
            });
            firms / rows
        };
        let [large, small] = [Good::Cloth, Good::Flour].map(crowding);
        assert!(large * 2 < small, "{large} {small}");
        Ok(())
    }

    #[test]
    fn a_world_has_the_same_railway_however_its_firms_are_grouped() -> Result<()> {
        let routes = |firms| -> Result<BTreeSet<(Position, Position)>> {
            let scenario = world(firms)?;
            let railway = &scenario.config().railway;
            let railways = (scenario.population_rows()..scenario.actors())
                .filter_map(|row| scenario.opening_actor(row))
                .filter(|actor| actor.kind == ActorKind::Firm(Good::Railway));
            assert_eq!(railways.count(), railway.companies.len());
            let sidings = railway
                .connections
                .iter()
                .filter_map(|connection| scenario.row_of(connection.firm))
                .filter_map(|row| scenario.opening_actor(row.0))
                .map(|actor| actor.position)
                .collect::<BTreeSet<_>>();
            Ok(railway
                .segments
                .iter()
                .filter(|segment| !sidings.contains(&segment.from))
                .map(|segment| (segment.from.min(segment.to), segment.from.max(segment.to)))
                .collect())
        };
        let alone = routes(GroupTarget::EACH)?;
        assert!(alone.len() > 500, "{}", alone.len());
        assert_eq!(routes(GroupTarget::at_least_one(4_000))?, alone);
        assert_eq!(routes(GroupTarget::at_least_one(300))?, alone);
        Ok(())
    }

    #[test]
    fn stores_get_finer_rows_only_in_worlds_made_since_influence_counts() -> Result<()> {
        let stores = |version: u32| -> Result<usize> {
            let mut config = world(GroupTarget::at_least_one(4_000))?.config().clone();
            config.version = version.try_into()?;
            let firms = Firms::generated(&config, &ResourceGeography::new(&config)?);
            assert!(firms.groups().len() <= 4_000);
            Ok(firms
                .groups()
                .iter()
                .filter(|group| firms.firm(group.first).model == EnterpriseModel::Store)
                .count())
        };
        let [before, since] = [stores(12)?, stores(13)?];
        assert!(before * 2 < since, "{before} {since}");
        Ok(())
    }

    #[test]
    fn worlds_saved_before_firms_had_attributes_keep_their_firms() -> Result<()> {
        let mut config = world(GroupTarget::at_least_one(4_000))?.config().clone();
        config.version = 10.try_into()?;
        assert_eq!(config.model_firms(), 4_000);
        assert!((0..4_000).all(|firm| (7..=8).contains(&config.establishments(firm))));
        Ok(())
    }
}
