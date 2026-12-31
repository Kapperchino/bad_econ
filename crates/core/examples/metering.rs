use bad_econ_core::model::{Result, model, projection};
use std::time::Instant;

const METERS: usize = 1_000_000;
const WARMUP: u32 = 4;
const DAYS: u32 = 12;
const SAMPLES: usize = 6;

macro_rules! network {
    ($name:ident, $($cadence:tt)*) => {
        #[model]
        mod $name {
            pub struct Meter {
                pub network: Ref<Network>,
                pub units: u64,
                pub active: bool,
            }

            pub struct Network {
                pub total: u64,
            }

            impl Meter {
                fn record(&mut self) {
                    if self.index() == self.day() {
                        self.units += 5u64;
                    }
                }
            }

            impl Network {
                $($cadence)*
                fn total(&mut self, meters: &[Meter]) {
                    self.total = meters
                        .iter()
                        .filter(|meter| meter.network.row() == self.index() && meter.active)
                        .map(|meter| meter.units)
                        .sum::<u64>();
                }
            }
        }
    };
}

network!(derived,);
network!(recount, #[every(1)]);

struct Trial {
    device: String,
    workgroup: u32,
    sample: Box<dyn FnMut() -> Result<f64>>,
    times: Vec<f64>,
}

impl Trial {
    fn measure(&mut self) -> Result<()> {
        self.times.push((self.sample)()?);
        Ok(())
    }

    fn median(mut self) -> f64 {
        self.times.sort_by(f64::total_cmp);
        let mid = self.times.len() / 2;
        (self.times[mid - 1] + self.times[mid]) / 2.0
    }
}

macro_rules! trial {
    ($name:ident) => {{
        use $name::{Meter, Network};
        let mut game = $name::builder();
        game.create(1, |_| Network { total: 0 })
            .create(METERS, |index| Meter {
                network: 0,
                units: 9,
                active: index % 2 == 0,
            });
        let mut world = game.open(1234)?;
        let totals = projection!(Network, |total| total);
        world.run(WARMUP)?;
        let mut day = WARMUP;
        let device = world.device.name.clone();
        let workgroup = world.device.workgroup();
        let sample = move || {
            let start = Instant::now();
            world.run(DAYS)?;
            let values = totals.read(&world)?;
            let elapsed = start.elapsed();
            day += DAYS;
            let active = u64::from(day.div_ceil(2));
            assert_eq!(values, [METERS as u64 / 2 * 9 + active * 5]);
            Ok(elapsed.as_secs_f64() * 1000.0 / f64::from(DAYS))
        };
        Trial {
            device,
            workgroup,
            sample: Box::new(sample),
            times: Vec::with_capacity(SAMPLES),
        }
    }};
}

fn main() -> Result<()> {
    let mut derived = trial!(derived);
    let mut recount = trial!(recount);
    for pass in 0..SAMPLES {
        let order = match pass % 2 {
            0 => [&mut derived, &mut recount],
            _ => [&mut recount, &mut derived],
        };
        for trial in order {
            trial.measure()?;
        }
    }
    let observations = [("inferred", &derived), ("recount", &recount)].map(|(workload, trial)| {
        bad_econ_diagnostics::Throughput {
            device: &trial.device,
            workgroup: trial.workgroup,
            workload,
            rows: METERS,
            milliseconds: &trial.times,
        }
    });
    bad_econ_diagnostics::Database::default()
        .record(bad_econ_diagnostics::Report::Throughput, &observations)?;
    println!("{METERS} meters, one edit per day, {SAMPLES} batches of {DAYS} days");
    println!(
        "Median with inferred changes     {:.3} ms/day",
        derived.median()
    );
    println!(
        "Median with a daily recount      {:.3} ms/day",
        recount.median()
    );
    Ok(())
}
