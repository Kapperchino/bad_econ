use crate::{
    gift::AtomicWords,
    index::IndexInput,
    system,
    system::{LaneMode, Lanes, SystemInstance},
    table::Domain,
    world::World,
};
use bad_econ_compute::{
    gpu::profiling::{DeviceSpan, DeviceTimer},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::{sync::Mutex, time::Duration};

#[derive(CubeType, CubeLaunch)]
struct Distribution {
    index: IndexInput,
    stats: AtomicWords,
    owners: u32,
}

#[system(threads)]
fn occupancy(input: Config<Distribution>, members: Members) {
    let sample = input.value;
    if members.item < sample.owners {
        let size = sample.index.held(members.item);
        if size > 0 {
            sample.stats[0].fetch_add(1u32);
            sample.stats[1].fetch_max(size);
        }
    }
}

#[derive(Default)]
struct Skew {
    owners: usize,
    occupied: u32,
    largest: u32,
}

impl Skew {
    fn measure(system: &SystemInstance, world: &World) -> Option<Self> {
        let id = system
            .spec
            .indexes
            .iter()
            .find(|id| matches!(id.domain, Domain::Rows(_)))?;
        let index = world.index(*id);
        let owners = index.domain;
        let stats = world.device.tensor(&[0, 0]);
        dispatch(
            &world.device,
            occupancy,
            Tiling::items(owners),
            DistributionLaunch {
                index: index.input(),
                stats: stats.buffer_arg(),
                owners: owners as u32,
            },
        );
        let values = world.device.read_range(&stats, 0, 2).ok()?;
        Some(Self {
            owners,
            occupied: values[0],
            largest: values[1],
        })
    }
}

#[derive(Default)]
struct Samples {
    shape: Vec<usize>,
    single: Vec<Duration>,
    parallel: Vec<Duration>,
    turns: usize,
    skew: Option<Skew>,
    selectivity: Option<Rate>,
}

const RETUNE: usize = 256;
const TRIALS: usize = 3;

impl Samples {
    fn shape(system: &SystemInstance, world: &World) -> Vec<usize> {
        system
            .work
            .iter()
            .flat_map(|work| {
                [
                    world.table(work.source).rows,
                    work.owners.map_or(1, |owner| world.table(owner).rows),
                ]
                .map(|rows| rows.max(1).ilog2() as usize)
            })
            .collect()
    }

    fn select(&self, parallel: LaneMode, initial: LaneMode) -> LaneMode {
        match (self.single.len(), self.parallel.len()) {
            (a, b) if a < TRIALS || b < TRIALS => match a.cmp(&b) {
                std::cmp::Ordering::Less => LaneMode::Single,
                std::cmp::Ordering::Greater => parallel,
                std::cmp::Ordering::Equal => initial,
            },
            _ if self.single[TRIALS / 2] < self.parallel[TRIALS / 2] => LaneMode::Single,
            _ => parallel,
        }
    }

    fn needs_sample(&self) -> bool {
        self.single.len() < TRIALS || self.parallel.len() < TRIALS
    }
}

struct Rate {
    visited: u64,
    accepted: u64,
}

impl Rate {
    fn read(world: &World, counters: &crate::Buffer) -> Option<Self> {
        let words = world.device.read_range(counters, 0, 4).ok()?;
        let total = |at: usize| u64::from(words[at]) + (u64::from(words[at + 1]) << 32);
        Some(Self {
            visited: total(0),
            accepted: total(2),
        })
    }
}

pub(super) enum Timing {
    Filters(crate::Buffer),
    Existing(Duration),
    Trial(DeviceTimer),
    Idle,
}

#[derive(Default)]
pub(super) struct Adaptive(Mutex<Samples>);

impl Adaptive {
    pub fn mode(&self, system: &SystemInstance, world: &World) -> LaneMode {
        let initial = world.query_mode(system.spec.lanes, system.work);
        let parallel = world.lane_mode(Lanes::Search);
        let samples = self.0.lock().expect("query timings");
        match parallel {
            LaneMode::Single => initial,
            _ if samples.turns >= RETUNE || samples.shape != Samples::shape(system, world) => {
                initial
            }
            _ => samples.select(parallel, initial),
        }
    }

    pub fn begin(
        &self,
        system: &SystemInstance,
        world: &World,
        configs: &mut Vec<bad_econ_compute::system::BoundArgument>,
    ) -> Timing {
        let mut samples = self.0.lock().expect("query timings");
        let shape = Samples::shape(system, world);
        if samples.turns >= RETUNE || samples.shape != shape {
            *samples = Samples {
                shape,
                ..Samples::default()
            };
        }
        samples.turns += 1;
        let eligible = samples.needs_sample() && world.lane_mode(Lanes::Search) != LaneMode::Single;
        let filtered = system
            .work
            .iter()
            .any(|work| work.tuning == bad_econ_compute::system::QueryTuning::Filtered);
        match world.device.meter.measured() {
            _ if filtered && samples.turns == 2 * TRIALS + 1 => {
                let counters = world.device.tensor(&[0; 4]);
                configs.push(crate::model::Selectivity::argument(&counters));
                Timing::Filters(counters)
            }
            Some(time) if eligible => Timing::Existing(time),
            None if eligible
                && samples.turns <= 12
                && samples.shape.iter().step_by(2).any(|&size| size >= 6) =>
            {
                DeviceTimer::device(&world.device).map_or(Timing::Idle, Timing::Trial)
            }
            _ => Timing::Idle,
        }
    }

    pub fn finish(&self, timing: Timing, system: &SystemInstance, world: &World) {
        let elapsed = match timing {
            Timing::Filters(counters) => {
                self.0.lock().expect("query timings").selectivity = Rate::read(world, &counters);
                None
            }
            Timing::Existing(start) => world
                .device
                .meter
                .measured()
                .map(|end| end.saturating_sub(start)),
            Timing::Trial(timer) => timer
                .stop(&world.device)
                .ok()
                .flatten()
                .and_then(DeviceSpan::elapsed),
            Timing::Idle => None,
        };
        if let Some(elapsed) = elapsed.filter(|time| !time.is_zero()) {
            let mut samples = self.0.lock().expect("query timings");
            if samples.single.is_empty() && samples.parallel.is_empty() {
                samples.skew = Skew::measure(system, world);
            }
            let times = match system.lane_mode {
                LaneMode::Single => &mut samples.single,
                _ => &mut samples.parallel,
            };
            if times.len() < TRIALS {
                times.push(elapsed);
                times.sort_unstable();
            }
        }
    }

    pub fn explanation(&self) -> String {
        let samples = self.0.lock().expect("query timings");
        let skew = samples
            .skew
            .as_ref()
            .map(|load| {
                format!(
                    ", occupied {}/{}, largest partition {}",
                    load.occupied, load.owners, load.largest
                )
            })
            .unwrap_or_default();
        let rate = samples
            .selectivity
            .as_ref()
            .map(|r| format!(", filters kept {}/{}", r.accepted, r.visited))
            .unwrap_or_default();
        format!(
            "    GPU samples single {:?}, parallel {:?}{skew}{rate}",
            samples.single, samples.parallel
        )
    }
}
