use super::Position;
use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Site {
    pub order: u32,
    pub count: u32,
    pub position: Position,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Cluster {
    sites: Vec<Site>,
    company: u64,
    loss: u64,
}

impl Cluster {
    pub const COMPANY: u64 = 2_000;

    pub fn new(sites: Vec<Site>, company: u64) -> Self {
        let center = Self::center(&sites);
        let apart = sites
            .iter()
            .map(|site| u64::from(site.count) * u64::from(center.distance(site.position)))
            .sum::<u64>();
        Self {
            loss: apart + sites.len().saturating_sub(1) as u64 * company,
            sites,
            company,
        }
    }

    fn center(sites: &[Site]) -> Position {
        let count = sites
            .iter()
            .map(|site| u64::from(site.count))
            .sum::<u64>()
            .max(1);
        let middle = |along: fn(&Site) -> u32| {
            let whole = sites
                .iter()
                .map(|site| u64::from(along(site)) * u64::from(site.count))
                .sum::<u64>();
            (whole / count) as u32
        };
        Position {
            x: middle(|site| site.position.x),
            y: middle(|site| site.position.y),
        }
    }

    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    pub fn first(&self) -> u32 {
        self.sites
            .iter()
            .map(|site| site.order)
            .min()
            .unwrap_or_default()
    }

    fn halved(mut self) -> Vec<Self> {
        let spread = |along: fn(&Site) -> u32| {
            let places = || self.sites.iter().map(along);
            places().max().unwrap_or(0) - places().min().unwrap_or(0)
        };
        let across = spread(|site| site.position.x) >= spread(|site| site.position.y);
        self.sites.sort_unstable_by_key(|site| {
            let Position { x, y } = site.position;
            match across {
                true => (x, y, site.order),
                false => (y, x, site.order),
            }
        });
        let half = self.sites.split_off(self.sites.len() / 2);
        [self.sites, half]
            .into_iter()
            .filter(|sites| !sites.is_empty())
            .map(|sites| Self::new(sites, self.company))
            .collect()
    }
}

struct Ranked {
    crowded: bool,
    cluster: Cluster,
}

impl Ranked {
    fn new(cluster: Cluster, most: usize) -> Self {
        Self {
            crowded: cluster.sites.len() > most,
            cluster,
        }
    }

    fn rank(&self) -> (bool, u64, usize, Reverse<u32>) {
        (
            self.crowded,
            self.cluster.loss,
            self.cluster.sites.len(),
            Reverse(self.cluster.first()),
        )
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.rank() == other.rank()
    }
}

impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Trade {
    pub classes: Vec<Cluster>,
    pub influence: u64,
}

impl Trade {
    fn firms(&self) -> u64 {
        self.classes
            .iter()
            .map(|class| class.sites.len() as u64)
            .sum()
    }

    fn weight(&self) -> u64 {
        self.firms() * self.influence
    }

    fn first(&self) -> u32 {
        self.classes
            .iter()
            .map(Cluster::first)
            .min()
            .unwrap_or_default()
    }

    fn fitting(self, rows: usize) -> Vec<Cluster> {
        match self.classes.len() <= rows {
            true => self.classes,
            false => {
                let company = self.classes.iter().map(|class| class.company).max();
                let sites = self.classes.into_iter().flat_map(|class| class.sites);
                vec![Cluster::new(sites.collect(), company.unwrap_or_default())]
            }
        }
    }
}

pub(super) fn split_by_influence(
    mut trades: Vec<Trade>,
    target: usize,
    most: usize,
) -> Vec<Cluster> {
    trades.sort_by_key(|trade| (Reverse(trade.influence), trade.first()));
    let whole = trades.iter().map(Trade::weight).sum::<u64>();
    let others = (0..trades.len() as u64).rev();
    trades
        .into_iter()
        .zip(others)
        .scan((target as u64, whole), |(rows, left), (trade, others)| {
            let weight = trade.weight();
            let fair = (*rows * weight + *left / 2) / (*left).max(1);
            let own = fair
                .min(rows.saturating_sub(others))
                .clamp(1, trade.firms().max(1));
            *rows = rows.saturating_sub(own);
            *left -= weight;
            Some(split_to(trade.fitting(own as usize), own as usize, most))
        })
        .flatten()
        .collect()
}

pub(super) fn split_to(trades: Vec<Cluster>, target: usize, most: usize) -> Vec<Cluster> {
    let room = target.saturating_sub(trades.len());
    let ranked = trades
        .into_iter()
        .map(|cluster| Ranked::new(cluster, most))
        .collect::<BinaryHeap<_>>();
    (0..room)
        .fold(ranked, |mut ranked, _| {
            let halves = ranked.pop().map(|largest| largest.cluster.halved());
            ranked.extend(
                halves
                    .into_iter()
                    .flatten()
                    .map(|half| Ranked::new(half, most)),
            );
            ranked
        })
        .into_iter()
        .flat_map(|ranked| {
            let Cluster { sites, company, .. } = ranked.cluster;
            sites
                .chunks(most)
                .map(|sites| Cluster::new(sites.to_vec(), company))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trade(sites: u32, spread: u32, first: u32) -> Cluster {
        Cluster::new(
            (0..sites)
                .map(|site| Site {
                    order: first + site,
                    count: 1,
                    position: Position {
                        x: site * 7_919 % spread,
                        y: site * 6_101 % spread,
                    },
                })
                .collect(),
            0,
        )
    }

    #[test]
    fn firms_others_depend_on_get_finer_rows_within_the_limit() {
        let shared = |target| {
            let trades = [(600, 0, 1), (300, 600, 10), (3, 900, 1)]
                .into_iter()
                .map(|(sites, first, influence)| Trade {
                    classes: vec![trade(sites, 10_000, first)],
                    influence,
                })
                .collect();
            split_by_influence(trades, target, 600)
        };
        let rows = |clusters: &[Cluster], firms: std::ops::Range<u32>| {
            clusters
                .iter()
                .filter(|cluster| firms.contains(&cluster.first()))
                .count()
        };
        let few = shared(121);
        assert_eq!(few.len(), 121);
        assert_eq!([rows(&few, 0..600), rows(&few, 600..900)], [19, 101]);
        let many = shared(500);
        assert_eq!(many.len(), 500);
        assert_eq!(rows(&many, 600..900), 300);
        let firms = many
            .iter()
            .map(|cluster| cluster.sites().len())
            .sum::<usize>();
        assert_eq!(firms, 903);
    }

    #[test]
    fn trades_spread_further_apart_get_more_rows_and_no_firm_is_lost() {
        let trades = vec![
            trade(400, 100, 0),
            trade(400, 10_000, 400),
            trade(3, 10, 800),
        ];
        let clusters = split_to(trades, 100, 60);
        assert_eq!(clusters.len(), 100);
        let mut orders = clusters
            .iter()
            .flat_map(|cluster| cluster.sites().iter().map(|site| site.order))
            .collect::<Vec<_>>();
        orders.sort_unstable();
        assert_eq!(orders, (0..803).collect::<Vec<_>>());
        assert!(clusters.iter().all(|cluster| cluster.sites().len() <= 60));
        let far = clusters
            .iter()
            .filter(|cluster| (400..800).contains(&cluster.first()))
            .count();
        assert!(far > clusters.len() / 2, "{far}");
    }
}
