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

#[model]
mod deliveries {
    #[derive(Default, Debug, PartialEq)]
    pub struct Dock {
        #[queue]
        pub arrivals: [u32; 3],
        pub received: u32,
        pub waiting: u32,
    }

    impl Dock {
        #[at(0)]
        fn books(&mut self) {
            self.arrivals.schedule(2u32);
            self.arrivals.schedule(1u32);
            self.arrivals.schedule(1u32);
        }

        #[when(arrivals)]
        fn deliver(&mut self) {
            self.received += 1;
            if self.received == 1 {
                self.arrivals.schedule(0u32);
            }
        }

        fn count(&mut self) {
            self.waiting = self.arrivals.pending();
        }
    }
}

#[test]
fn queued_deadlines_drain_a_snapshot_and_rewind_on_overflow_on_gpu() -> Result<()> {
    use deliveries::Dock;
    let mut game = deliveries::builder();
    game.create(1, |_| Dock::default());
    let mut world = game.open(5)?;
    world.advance()?;
    assert_eq!(world.entities::<Dock>()?[0].waiting, 3);
    let saved = world.checkpoint()?;
    world.advance()?;
    let pending = world.entities::<Dock>()?;
    assert_eq!(pending[0].received, 2);
    assert_eq!(pending[0].waiting, 2);
    world.advance()?;
    let complete = world.entities::<Dock>()?;
    assert_eq!(complete[0].received, 4);
    assert_eq!(complete[0].waiting, 0);
    world.restore(&saved)?;
    world.run(2)?;
    assert_eq!(world.entities::<Dock>()?, complete);
    let mut game = deliveries::builder();
    game.create(1, |_| Dock {
        arrivals: [0, 5, 0],
        ..Dock::default()
    });
    let mut world = game.open(5)?;
    assert!(
        world
            .advance()
            .unwrap_err()
            .to_string()
            .contains("SeatsExhausted")
    );
    assert_eq!(world.entities::<Dock>()?[0].arrivals, [0, 5, 0]);
    Ok(())
}
