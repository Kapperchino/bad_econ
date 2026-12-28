#[path = "crew_storage/packing.rs"]
mod packing;

use anyhow::{Context, Result};
use bad_econ_compute::Device;
use bad_econ_core::table::{Extents, Table};
use bad_econ_domain::{
    CREW_SEATS, CREW_WORDS, Detail, Economy, Experiment, GroupTarget, SEAT_WORDS, Scenario, State,
};
use bad_econ_simulation::Simulation;
use bad_econ_world::tables::Crew;
use clap::Parser;
use std::num::NonZeroU32;

#[derive(Parser)]
#[command(about = "Pack and verify employment links from an audited GPU world")]
struct Study {
    #[arg(long, default_value_t = 1_000_000)]
    people: u32,
    #[arg(long, default_value = "10000")]
    groups: NonZeroU32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 60)]
    days: u32,
    #[arg(long, default_value_t = 1)]
    overflow_per_row: usize,
}

struct Occupancy {
    rows: usize,
    allocated: usize,
    links: usize,
    full: usize,
}

impl Occupancy {
    fn of(state: &State) -> Result<Self> {
        let seats = state.crews.chunks_exact(CREW_WORDS);
        let actors = &state.actors;
        (seats.len() == actors.len())
            .then_some(())
            .context("choose fewer groups than people to enable employment crews")?;
        let counts = seats
            .enumerate()
            .filter(|(row, _)| actors.kind(*row).is_household())
            .map(|(_, row)| {
                row[..CREW_SEATS * SEAT_WORDS]
                    .chunks_exact(SEAT_WORDS)
                    .filter(|seat| seat[1] > 0)
                    .count()
            });
        let rows = actors.len() - actors.firms();
        let allocated = match rows == actors.first_firm() {
            true => rows,
            false => actors.len(),
        };
        let mut occupied = Self {
            rows,
            allocated,
            links: 0,
            full: 0,
        };
        for count in counts {
            occupied.links += count;
            occupied.full += usize::from(count == CREW_SEATS);
        }
        Ok(occupied)
    }

    fn report(&self, overflow: usize) {
        let bytes = size_of::<u32>();
        let fixed = self.rows * CREW_SEATS * SEAT_WORDS;
        let table = Crew::schema();
        let stride = table.capacity(self.allocated);
        let words = table.layout(&Extents::default()).row_words();
        let offsets = self.rows + 1;
        let sparse = offsets + self.links * SEAT_WORDS;
        let reserved = self.rows * overflow * SEAT_WORDS;
        println!(
            "{} household rows, {} occupied seats, {} full rows",
            self.rows, self.links, self.full
        );
        println!("Fixed employment records       {} bytes", fixed * bytes);
        println!("CSR records with offsets       {} bytes", sparse * bytes);
        println!(
            "CSR with overflow of {overflow} per row  {} bytes",
            (sparse + reserved) * bytes
        );
        println!(
            "Full dense crew table including daily scratch and other links  {} bytes",
            stride * words * bytes
        );
    }
}

fn main() -> Result<()> {
    let study = Study::parse();
    let scenario = Scenario::for_people(
        study.people,
        Detail::from(GroupTarget::at_least_one(study.groups.get())),
        Economy::Industrial,
        study.seed,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario, Device::shared()?)?;
    (0..study.days).try_for_each(|_| simulation.advance())?;
    let state = simulation.download()?;
    let occupancy = Occupancy::of(&state)?;
    occupancy.report(study.overflow_per_row);
    packing::benchmark(
        simulation.device(),
        &state,
        occupancy.links,
        study.overflow_per_row,
    )
}
