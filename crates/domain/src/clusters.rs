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
    loss: u64,
}

impl Cluster {
    pub fn new(sites: Vec<Site>) -> Self {
        let center = Self::center(&sites);
        let loss = sites
            .iter()
            .map(|site| u64::from(site.count) * u64::from(center.distance(site.position)))
            .sum();
        Self { sites, loss }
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
            .map(Self::new)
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
            let Cluster { sites, .. } = ranked.cluster;
            sites
                .chunks(most)
                .map(|sites| Cluster::new(sites.to_vec()))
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
        )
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
        assert!(far > 80, "{far}");
    }
}
