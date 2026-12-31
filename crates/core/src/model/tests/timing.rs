use super::{Result, model};

#[model]
mod yard {
    #[derive(Default, Debug, PartialEq)]
    pub struct Job {
        pub wait: u32,
        #[timer]
        pub delivery: u32,
        pub arrivals: u32,
        pub checks: u32,
    }

    impl Job {
        #[at(1)]
        fn dispatch(&mut self) {
            self.delivery.schedule(self.wait);
        }

        #[every(2, starting = 2)]
        fn inspect(&mut self) {
            self.checks += 1;
            if self.wait == 3 {
                self.delivery.cancel();
            }
        }

        #[when(delivery)]
        fn deliver(&mut self) {
            self.arrivals += 1;
            if self.arrivals == 1 {
                self.delivery.schedule(2);
            }
        }
    }
}

#[test]
fn scheduled_jobs_cancel_reschedule_and_replay_from_a_pending_delivery_on_gpu() -> Result<()> {
    use yard::Job;
    let mut builder = yard::builder();
    builder.create(4, |row| Job {
        wait: row as u32,
        ..Job::default()
    });
    let mut world = builder.open(7)?;
    world.run(2)?;
    let saved = world.checkpoint()?;
    let pending = world.entities::<Job>()?;
    assert_eq!(pending[0].arrivals, 1);
    assert_eq!(pending[1].delivery, 3);
    assert_eq!(pending[2].checks, 0);
    world.run(4)?;
    let jobs = world.entities::<Job>()?;
    assert!(jobs.iter().all(|job| job.delivery == 0 && job.checks == 2));
    assert_eq!(
        jobs.iter().map(|job| job.arrivals).collect::<Vec<_>>(),
        [2, 2, 2, 0]
    );
    world.restore(&saved)?;
    world.run(4)?;
    assert_eq!(world.entities::<Job>()?, jobs);
    Ok(())
}
