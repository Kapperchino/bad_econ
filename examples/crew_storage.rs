#[path = "crew_storage/packing.rs"]
mod packing;

use anyhow::{Context, Result};
use bad_econ_compute::Device;
use bad_econ_core::{
    schedule::Driver,
    table::{Extents, Table, TableName},
};
use bad_econ_domain::{
    CREW_SEATS, CREW_WORDS, Detail, Economy, Experiment, Field, GroupTarget, SEAT_WORDS, Scenario,
    State,
};
use bad_econ_simulation::Simulation;
use bad_econ_world::tables::{Crew, INLINE_SEATS};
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

struct HouseholdSizes {
    occupied: Vec<u64>,
    vacancies: usize,
}

impl HouseholdSizes {
    fn of(state: &State) -> Self {
        let households = state.actors.len() - state.actors.firms();
        let mut occupied = (0..state.actors.len())
            .filter(|&row| state.actors.kind(row).is_household())
            .map(|row| state.get(Field::LivingMembers, row))
            .filter(|&count| count > 0)
            .collect::<Vec<_>>();
        occupied.sort_unstable();
        Self {
            vacancies: households - occupied.len(),
            occupied,
        }
    }

    fn percentile(&self, percent: usize) -> u64 {
        let rank = (percent * self.occupied.len())
            .div_ceil(100)
            .saturating_sub(1);
        self.occupied.get(rank).copied().unwrap_or_default()
    }

    fn report(&self) {
        println!(
            "{} living people, {} occupied household rows, {} vacancies",
            self.occupied.iter().sum::<u64>(),
            self.occupied.len(),
            self.vacancies,
        );
        println!(
            "People per occupied row     minimum {}    median {}    p95 {}    p99 {}    maximum {}",
            self.percentile(0),
            self.percentile(50),
            self.percentile(95),
            self.percentile(99),
            self.percentile(100),
        );
    }
}

struct Occupancy {
    rows: usize,
    overflow_rows: usize,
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
        let households = seats
            .enumerate()
            .filter(|(row, _)| actors.kind(*row).is_household())
            .map(|(_, row)| &row[..CREW_SEATS * SEAT_WORDS]);
        let mut occupied = Self {
            rows: actors.len() - actors.firms(),
            overflow_rows: 0,
            links: 0,
            full: 0,
        };
        for row in households {
            let seats = row.chunks_exact(SEAT_WORDS).filter(|seat| seat[1] > 0);
            let count = seats.count();
            let mut overflow = row[INLINE_SEATS * SEAT_WORDS..].chunks_exact(SEAT_WORDS);
            occupied.overflow_rows += usize::from(overflow.any(|seat| seat[1] > 0));
            occupied.links += count;
            occupied.full += usize::from(count == CREW_SEATS);
        }
        Ok(occupied)
    }

    fn report(&self, overflow: usize, world: &bad_econ_core::world::World) {
        let bytes = size_of::<u32>();
        let fixed = self.rows * CREW_SEATS * SEAT_WORDS;
        let table = Crew::schema();
        let stride = world.table(Crew::NAME).stride;
        let live_words = world.table_words(Crew::NAME);
        let words = table.logical(&Extents::default()).row_words();
        let offsets = self.rows + 1;
        let sparse = offsets + self.links * SEAT_WORDS;
        let reserved = self.rows * overflow * SEAT_WORDS;
        println!(
            "{} household rows, {} occupied seats, {} rows with workers in overflow, {} full rows",
            self.rows, self.links, self.overflow_rows, self.full
        );
        println!("Fixed employment records       {} bytes", fixed * bytes);
        println!("CSR records with offsets       {} bytes", sparse * bytes);
        println!(
            "CSR with overflow of {overflow} per row  {} bytes",
            (sparse + reserved) * bytes
        );
        println!(
            "Live crew table with {INLINE_SEATS} inline seats, overflow, daily scratch and other links  {} bytes",
            live_words * bytes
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
    HouseholdSizes::of(&state).report();
    occupancy.report(study.overflow_per_row, simulation.world());
    packing::benchmark(
        simulation.device(),
        &state,
        occupancy.links,
        study.overflow_per_row,
    )
}
