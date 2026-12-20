use crate::{
    spatial::SpatialGrid,
    state::ActorTable,
    tables::{Ground, GroundMirror, Grounds},
};
use bad_econ_compute::{
    Device,
    storage::segments::{Member, Segmented},
};
use bad_econ_core::{
    bundle,
    operator::{Level, Places},
    parameters,
    table::Ref,
    world::TableStore,
};
use bad_econ_domain::{ActorRows, OccupiedGround, Position, State};
use cubecl::prelude::*;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::Arc;

const HAMLET_ROWS: u32 = 32;
const PATCH: u32 = 16;
const GROUND_SIDE: u32 = 1024;
const WALK: u32 = 3;
const UNMAPPED: u32 = u32::MAX;
const DISTRICT_REACHES: [u32; 2] = [4 * WALK, 16 * WALK];
const REMAP_DAYS: u64 = 30;
const NEAREST_ROUNDS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Survey {
    Kept,
    Remapped,
}

impl Survey {
    fn on(day: u64) -> Self {
        match (day, day % REMAP_DAYS) {
            (1.., 0) => Self::Remapped,
            _ => Self::Kept,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    x: u32,
    y: u32,
    rows: u32,
}

impl Place {
    fn distance(self, other: Self) -> u32 {
        self.x.abs_diff(other.x) + self.y.abs_diff(other.y)
    }
}

fn scattered(value: u32) -> u32 {
    let value = (value ^ (value >> 16)).wrapping_mul(0x85eb_ca6b);
    value ^ (value >> 13)
}

fn root(heads: &[usize], index: usize) -> usize {
    let mut head = index;
    while heads[head] != head {
        head = heads[head];
    }
    head
}

#[derive(Clone, Copy)]
enum Movers {
    Everyone,
    Hamlets,
}

impl Movers {
    fn include(self, place: Place) -> bool {
        match self {
            Self::Everyone => true,
            Self::Hamlets => place.rows < HAMLET_ROWS,
        }
    }
}

#[derive(Clone)]
struct Clusters {
    side: u32,
    places: Vec<Place>,
    homes: Vec<usize>,
}

impl Clusters {
    fn new(side: u32, places: Vec<Place>) -> Self {
        Self {
            side,
            homes: (0..places.len()).collect(),
            places,
        }
    }

    fn heads(&self, reach: u32, movers: Movers) -> Vec<usize> {
        let grid = SpatialGrid {
            side: self.side.div_ceil(reach),
            tile: reach,
        };
        let buckets = Segmented::grouped(
            grid.cells() as usize,
            self.places.iter().enumerate().map(|(index, place)| Member {
                group: grid.cell(Position {
                    x: place.x,
                    y: place.y,
                }) as usize,
                entry: index,
            }),
        );
        let standing = |index: usize| {
            (
                self.places[index].rows,
                scattered(index as u32),
                index as u32,
            )
        };
        let leader = |index: usize| {
            let place = self.places[index];
            let around = |coordinate: u32| {
                let bucket = coordinate / reach;
                bucket.saturating_sub(1)..(bucket + 2).min(grid.side)
            };
            around(place.y)
                .flat_map(|row| around(place.x).map(move |column| row * grid.side + column))
                .flat_map(|bucket| buckets.group(bucket as usize))
                .copied()
                .filter(|_| movers.include(place))
                .filter(|&other| {
                    place.distance(self.places[other]) <= reach && standing(other) > standing(index)
                })
                .min_by_key(|&other| (place.distance(self.places[other]), Reverse(standing(other))))
                .unwrap_or(index)
        };
        let mut descending = (0..self.places.len()).collect::<Vec<_>>();
        descending.sort_unstable_by_key(|&index| Reverse(standing(index)));
        descending.into_iter().fold(
            (0..self.places.len()).collect::<Vec<_>>(),
            |mut heads, index| {
                heads[index] = heads[leader(index)];
                heads
            },
        )
    }

    fn adjoining(&self, ground: &[Place]) -> Vec<usize> {
        let cell = |x: u32, y: u32| (y * self.side + x) as usize;
        let occupied = ground.iter().enumerate().fold(
            vec![None; (self.side * self.side) as usize],
            |mut occupied, (index, place)| {
                occupied[cell(place.x, place.y)] = Some(index);
                occupied
            },
        );
        let peaks = ground.iter().zip(&self.homes).fold(
            vec![0; self.places.len()],
            |mut peaks, (place, &home)| {
                peaks[home] = place.rows.max(peaks[home]);
                peaks
            },
        );
        ground
            .iter()
            .enumerate()
            .flat_map(|(index, place)| {
                let east = (place.x + 1 < self.side).then_some(place.x + 1);
                let south = (place.y + 1 < self.side).then_some(place.y + 1);
                let west = place.x.checked_sub(1);
                [
                    east.map(|x| cell(x, place.y)),
                    south.map(|y| cell(place.x, y)),
                    east.zip(south).map(|(x, y)| cell(x, y)),
                    west.zip(south).map(|(x, y)| cell(x, y)),
                ]
                .into_iter()
                .flatten()
                .filter_map(|neighbour| occupied[neighbour])
                .map(move |other| (index, other))
            })
            .filter(|&(index, other)| {
                let gap = ground[index].rows.min(ground[other].rows);
                let peak = peaks[self.homes[index]].min(peaks[self.homes[other]]);
                2 * gap >= peak
            })
            .fold(
                (0..self.places.len()).collect::<Vec<_>>(),
                |mut heads, (index, other)| {
                    let first = root(&heads, self.homes[index]);
                    let second = root(&heads, self.homes[other]);
                    let heaviest = [first, second]
                        .into_iter()
                        .max_by_key(|&head| (self.places[head].rows, Reverse(head)))
                        .unwrap_or(first);
                    heads[first] = heaviest;
                    heads[second] = heaviest;
                    heads
                },
            )
    }

    fn built_up(self, ground: &[Place]) -> Self {
        let heads = self.adjoining(ground);
        let roots = (0..heads.len())
            .map(|index| root(&heads, index))
            .collect::<Vec<_>>();
        self.merged(roots)
    }

    fn joined(self, reach: u32, movers: Movers) -> Self {
        let heads = self.heads(reach, movers);
        self.merged(heads)
    }

    fn merged(self, heads: Vec<usize>) -> Self {
        let (ranks, mut places) = heads.iter().enumerate().fold(
            (vec![0; heads.len()], Vec::new()),
            |(mut ranks, mut places), (index, &head)| {
                if index == head {
                    ranks[index] = places.len();
                    places.push(Place {
                        rows: 0,
                        ..self.places[index]
                    });
                }
                (ranks, places)
            },
        );
        heads
            .iter()
            .zip(&self.places)
            .for_each(|(&head, place)| places[ranks[head]].rows += place.rows);
        Self {
            side: self.side,
            homes: self.homes.iter().map(|&home| ranks[heads[home]]).collect(),
            places,
        }
    }

    fn reaches(&self, first: u32) -> impl Iterator<Item = u32> + use<> {
        let side = self.side;
        std::iter::successors(Some(first), |reach| Some(2 * reach))
            .take_while(move |&reach| reach < 4 * side)
    }

    fn settlements(self) -> Self {
        let ground = self.places.clone();
        let reaches = self.reaches(2 * WALK);
        let towns = self.joined(WALK, Movers::Everyone).built_up(&ground);
        reaches.fold(towns, |clusters, reach| {
            clusters.joined(reach, Movers::Hamlets)
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TownMap {
    map_size: u32,
    grid: SpatialGrid,
    town_of: Vec<u32>,
    pub occupied: Vec<OccupiedGround>,
    pub markets: Vec<Vec<u32>>,
    pub populations: Vec<u32>,
}

impl TownMap {
    fn grid(map_size: u32) -> SpatialGrid {
        let tile = map_size.div_ceil(GROUND_SIDE).max(PATCH);
        SpatialGrid {
            side: map_size.div_ceil(tile),
            tile,
        }
    }

    fn occupied(grid: SpatialGrid, actors: &ActorRows) -> Vec<OccupiedGround> {
        actors
            .iter()
            .fold(vec![0u32; grid.cells() as usize], |mut rows, actor| {
                rows[grid.cell(actor.position) as usize] += 1;
                rows
            })
            .into_iter()
            .zip(0..)
            .filter(|&(rows, _)| rows > 0)
            .map(|(rows, cell)| OccupiedGround { cell, rows })
            .collect()
    }

    pub fn of(map_size: u32, state: &State) -> Self {
        match state.ground.is_empty() {
            true => Self::new(map_size, &state.actors),
            false => Self::over(map_size, state.ground.clone()),
        }
    }

    pub fn new(map_size: u32, actors: &ActorRows) -> Self {
        Self::over(map_size, Self::occupied(Self::grid(map_size), actors))
    }

    fn over(map_size: u32, occupied: Vec<OccupiedGround>) -> Self {
        let grid = Self::grid(map_size);
        let places = occupied
            .iter()
            .map(|ground| Place {
                x: ground.cell % grid.side,
                y: ground.cell / grid.side,
                rows: ground.rows,
            })
            .collect::<Vec<_>>();
        let towns = Clusters::new(grid.side, places).settlements();
        let town_of = occupied.iter().zip(&towns.homes).fold(
            vec![UNMAPPED; grid.cells() as usize],
            |mut town_of, (ground, &town)| {
                town_of[ground.cell as usize] = town as u32;
                town_of
            },
        );
        let count = towns.places.len();
        let markets = std::iter::once((0..count as u32).collect())
            .chain(DISTRICT_REACHES.into_iter().scan(
                Clusters::new(grid.side, towns.places.clone()),
                |clusters, reach| {
                    *clusters = clusters.clone().joined(reach, Movers::Everyone);
                    Some(clusters.homes.iter().map(|&home| home as u32).collect())
                },
            ))
            .collect();
        Self {
            map_size,
            grid,
            town_of: claimed(
                grid,
                town_of,
                occupied.iter().map(|ground| ground.cell).collect(),
            ),
            occupied,
            markets,
            populations: towns.places.iter().map(|town| town.rows).collect(),
        }
    }

    pub fn town(&self, position: Position) -> usize {
        self.town_of[self.grid.cell(position) as usize] as usize
    }
}

fn claimed(grid: SpatialGrid, towns: Vec<u32>, occupied: Vec<u32>) -> Vec<u32> {
    let mut towns = towns;
    let mut frontier = VecDeque::from(occupied);
    while let Some(cell) = frontier.pop_front() {
        let (x, y) = (cell % grid.side, cell / grid.side);
        [
            (x > 0).then(|| cell - 1),
            (x + 1 < grid.side).then(|| cell + 1),
            (y > 0).then(|| cell - grid.side),
            (y + 1 < grid.side).then(|| cell + grid.side),
        ]
        .into_iter()
        .flatten()
        .for_each(|next| {
            if towns[next as usize] == UNMAPPED {
                towns[next as usize] = towns[cell as usize];
                frontier.push_back(next);
            }
        });
    }
    towns
}

#[derive(Clone)]
pub struct TownIndex {
    pub map: Arc<TownMap>,
    pub grounds: TableStore,
    pub markets: Vec<Level>,
}

#[parameters]
pub struct TownGrid {
    pub side: u32,
    pub tile: u32,
}

#[bundle]
pub struct HomeTowns {
    grounds: Grounds,
    grid: TownGrid,
}

#[cube]
impl HomeTowns {
    pub fn around(&self, x: u32, y: u32) -> u32 {
        let grid = SpatialGrid {
            side: self.grid.side,
            tile: self.grid.tile,
        };
        self.grounds
            .at(Ref::<Ground>::new(grid.cell_at(x, y)))
            .town()
    }

    pub fn of(&self, actors: &ActorTable, actor: u32) -> u32 {
        self.around(actors.x(actor), actors.y(actor))
    }
}

impl TownIndex {
    pub fn terms(&self) -> TownGrid {
        let SpatialGrid { side, tile } = self.map.grid;
        TownGrid { side, tile }
    }

    pub fn nationwide(&self) -> Vec<Level> {
        let everywhere = Level {
            places: Places::Lots { bits: 0 },
            shortest_trip: 0,
        };
        let (last, nearby) = self.markets.split_last().unzip();
        nearby
            .unwrap_or_default()
            .iter()
            .chain(std::iter::once(&everywhere))
            .chain(last)
            .cloned()
            .collect()
    }

    pub fn words(map_size: u32) -> usize {
        TownMap::grid(map_size).cells() as usize
    }

    pub fn new(device: &Device, map: TownMap) -> Self {
        Self {
            grounds: TableStore::filled::<Ground, GroundMirror, _>(
                device,
                &map.town_of,
                |grounds, row, &town| grounds.set_town(row, town),
            ),
            markets: std::iter::once(Level {
                places: Places::Spots { side: map.map_size },
                shortest_trip: 0,
            })
            .chain(map.markets.iter().map(|node_of| Level {
                places: Places::Areas {
                    node_of: device.tensor(node_of),
                    nodes: node_of.iter().max().map_or(1, |&node| node as usize + 1),
                },
                shortest_trip: 1,
            }))
            .chain(std::iter::once(Level {
                places: Places::Stalls {
                    side: map.map_size,
                    rounds: NEAREST_ROUNDS,
                },
                shortest_trip: 0,
            }))
            .collect(),
            map: Arc::new(map),
        }
    }

    pub fn grid(&self) -> SpatialGrid {
        self.map.grid
    }

    pub fn resurveyed(&self, device: &Device, day: u64, rows: &ActorRows) -> Option<Self> {
        match Survey::on(day) {
            Survey::Remapped => Some(Self::new(device, TownMap::new(self.map.map_size, rows))),
            Survey::Kept => None,
        }
    }

    pub fn after_moves(&self, device: &Device, day: u64, rows: &ActorRows) -> Self {
        self.resurveyed(device, day, rows)
            .unwrap_or_else(|| self.clone())
    }

    pub fn ground_after_moves(&self, day: u64, rows: &ActorRows) -> Vec<OccupiedGround> {
        match Survey::on(day) {
            Survey::Remapped => TownMap::new(self.map.map_size, rows).occupied,
            Survey::Kept => self.map.occupied.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_domain::{Experiment, Scenario};

    fn populated(clusters: &[(u32, u32, u32, u32)]) -> Result<ActorRows> {
        let initial = Scenario::industrial(257, 42, Experiment::Baseline)?.initial()?;
        let template = initial.actors.at(0);
        Ok(clusters
            .iter()
            .flat_map(|&(x, y, spread, rows)| {
                (0..rows).map(move |row| bad_econ_domain::Actor {
                    position: Position {
                        x: x + scattered(2 * row + 1) % spread,
                        y: y + scattered(2 * row + 2) % spread,
                    },
                    ..template
                })
            })
            .collect())
    }

    #[test]
    fn a_dense_city_is_one_town_and_villages_stay_apart() -> Result<()> {
        let actors = populated(&[
            (1_000, 1_000, 1, 250),
            (1_300, 1_000, 1, 250),
            (6_000, 6_000, 300, 9_000),
        ])?;
        let map = TownMap::new(10_000, &actors);
        let people = |x, y| map.populations[map.town(Position { x, y })];
        assert_eq!(people(1_000, 1_000), 250);
        assert_eq!(people(1_300, 1_000), 250);
        assert_eq!(people(6_150, 6_150), 9_000);
        Ok(())
    }

    #[test]
    fn isolated_farmsteads_join_a_town_and_empty_ground_is_claimed() -> Result<()> {
        let farmsteads = (0..40).map(|index| (200 * index, 9_000 - 200 * index, 1, 1));
        let clusters = farmsteads.chain([(5_000, 500, 1, 400)]).collect::<Vec<_>>();
        let map = TownMap::new(10_000, &populated(&clusters)?);
        assert!(map.populations.len() < 10, "{:?}", map.populations);
        assert!((0..10_000).step_by(37).all(|at| map.town(Position {
            x: at,
            y: 9_999 - at
        }) < map.populations.len()));
        Ok(())
    }

    #[test]
    fn saved_ground_rebuilds_the_same_map() -> Result<()> {
        let scenario = Scenario::industrial(5_000, 42, Experiment::Baseline)?;
        let initial = scenario.initial()?;
        let map = TownMap::of(scenario.config().map_size, &initial);
        let saved = State {
            ground: map.occupied.clone(),
            actors: initial.actors.iter().take(40).collect(),
            ..initial
        };
        assert_eq!(TownMap::of(scenario.config().map_size, &saved), map);
        Ok(())
    }

    #[test]
    fn markets_widen_from_each_town_to_its_surroundings() -> Result<()> {
        let clusters = (0..300)
            .map(|index| {
                (
                    scattered(3 * index + 1) % 9_900,
                    scattered(3 * index + 2) % 9_900,
                    40,
                    100,
                )
            })
            .collect::<Vec<_>>();
        let map = TownMap::new(10_000, &populated(&clusters)?);
        let nodes = map
            .markets
            .iter()
            .map(|level| {
                level
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
            })
            .collect::<Vec<_>>();
        assert_eq!(nodes[0], map.populations.len());
        assert!(
            nodes.is_sorted_by(|wide, narrow| wide > narrow),
            "{nodes:?}"
        );
        Ok(())
    }
}
