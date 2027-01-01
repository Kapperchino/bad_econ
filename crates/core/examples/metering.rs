use bad_econ_core::model::{Result, model, projection};
use std::time::Instant;

const METERS: usize = 1_000_000;
const WARMUP: u32 = 4;
const DAYS: u32 = 12;
const SAMPLES: usize = 6;

macro_rules! network {
    ($name:ident, [$($destination:literal)?], $($cadence:tt)*) => {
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
                        $(self.network = Ref::<Network>::new($destination);)?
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

network!(derived, [],);
network!(recount, [], #[every(1)]);
network!(moved, [1u32],);
network!(regrouped, [1u32], #[every(1)]);

#[derive(Clone, Copy)]
enum Change {
    Reading,
    Transfer,
}

impl Change {
    fn groups(self) -> usize {
        match self {
            Self::Reading => 1,
            Self::Transfer => 2,
        }
    }

    fn expected(self, day: u32) -> Vec<u64> {
        let active = u64::from(day.div_ceil(2));
        let opening = METERS as u64 / 2 * 9;
        match self {
            Self::Reading => vec![opening + active * 5],
            Self::Transfer => vec![opening - active * 9, active * 14],
        }
    }
}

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
    ($name:ident, $change:expr) => {{
        use $name::{Meter, Network};
        let change = $change;
        let mut game = $name::builder();
        game.create(change.groups(), |_| Network { total: 0 })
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
            assert_eq!(values, change.expected(day));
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
    compare(
        Change::Reading,
        trial!(derived, Change::Reading),
        trial!(recount, Change::Reading),
    )?;
    compare(
        Change::Transfer,
        trial!(moved, Change::Transfer),
        trial!(regrouped, Change::Transfer),
    )
}

fn compare(change: Change, mut derived: Trial, mut recount: Trial) -> Result<()> {
    for pass in 0..SAMPLES {
        let order = match pass % 2 {
            0 => [&mut derived, &mut recount],
            _ => [&mut recount, &mut derived],
        };
        for trial in order {
            trial.measure()?;
        }
    }
    let labels = match change {
        Change::Reading => ["inferred", "recount"],
        Change::Transfer => ["transfer_inferred", "transfer_recount"],
    };
    let observations = [(labels[0], &derived), (labels[1], &recount)].map(|(workload, trial)| {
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
    println!(
        "{METERS} meters, {} network(s), one edit per day, {SAMPLES} batches of {DAYS} days",
        change.groups()
    );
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
