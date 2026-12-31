use crate::{
    system::{LaneMode, Lanes, SystemInstance},
    world::World,
};
use std::{sync::Mutex, time::Duration};

#[derive(Default)]
struct Samples {
    shape: Vec<usize>,
    single: Vec<Duration>,
    parallel: Vec<Duration>,
}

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

    fn select(&self, parallel: LaneMode) -> LaneMode {
        match (self.single.len(), self.parallel.len()) {
            (a, b) if a < 3 || b < 3 => match a <= b {
                true => LaneMode::Single,
                false => parallel,
            },
            _ if self.single[1] < self.parallel[1] => LaneMode::Single,
            _ => parallel,
        }
    }

    fn needs_sample(&self) -> bool {
        self.single.len() < 3 || self.parallel.len() < 3
    }
}

#[derive(Default)]
pub(super) struct Adaptive(Mutex<Samples>);

impl Adaptive {
    pub fn mode(&self, system: &SystemInstance, world: &World) -> LaneMode {
        let plan = world.query_mode(system.spec.lanes, system.work);
        let parallel = world.lane_mode(Lanes::Search);
        let timed = world.device.meter.measured().is_some();
        let mut samples = self.0.lock().expect("query timings");
        match (parallel, timed, samples.shape.is_empty()) {
            (LaneMode::Single, ..) | (_, false, true) => plan,
            _ => {
                let shape = Samples::shape(system, world);
                if shape != samples.shape {
                    *samples = Samples {
                        shape,
                        ..Samples::default()
                    };
                }
                match (timed, samples.needs_sample()) {
                    (false, true) => plan,
                    _ => samples.select(parallel),
                }
            }
        }
    }

    pub fn record(&self, mode: LaneMode, elapsed: Duration) {
        let mut samples = self.0.lock().expect("query timings");
        let times = match mode {
            LaneMode::Single => &mut samples.single,
            _ => &mut samples.parallel,
        };
        if times.len() < 3 && !elapsed.is_zero() {
            times.push(elapsed);
            times.sort_unstable();
        }
    }

    pub fn explanation(&self) -> String {
        let samples = self.0.lock().expect("query timings");
        format!(
            "    GPU samples single {:?}, parallel {:?}",
            samples.single, samples.parallel
        )
    }
}
