use super::World;
use anyhow::Result;
use bad_econ_compute::gpu::profiling::Metering;
use std::{fmt, time::Duration};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfiledStep {
    pub name: String,
    pub launches: u64,
    pub elapsed: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub days: u32,
    pub steps: Vec<ProfiledStep>,
}

impl fmt::Display for Profile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let total = self
            .steps
            .iter()
            .map(|step| step.elapsed)
            .sum::<Duration>()
            .as_secs_f64()
            .max(f64::MIN_POSITIVE);
        self.steps.iter().try_for_each(|step| {
            let elapsed = step.elapsed.as_secs_f64();
            writeln!(
                formatter,
                "{:>9.3} ms a day {:>5.1}%  {} ({} launches)",
                elapsed * 1e3 / f64::from(self.days.max(1)),
                elapsed / total * 100.0,
                step.name,
                step.launches,
            )
        })
    }
}

impl Profile {
    pub fn of(world: &mut World, days: u32) -> Result<Self> {
        let meter = world.device.meter.clone();
        meter.start(Metering::Durations);
        let outcome = world.run(days).map(|_| ());
        let costs = meter.costs();
        meter.start(Metering::Off);
        outcome?;
        let mut steps = costs
            .into_iter()
            .map(|(name, cost)| ProfiledStep {
                name,
                launches: cost.launches,
                elapsed: cost.elapsed,
            })
            .collect::<Vec<_>>();
        steps.sort_by_key(|step| std::cmp::Reverse(step.elapsed));
        Ok(Self { days, steps })
    }
}
