use anyhow::Result;
use bad_econ_core::Device;
use bad_econ_core::model::prelude::*;
use bad_econ_core::{
    model,
    system::RowId,
    table,
    table::{At, Key, KeyCount, Ref},
    world::{TableStore, World},
};
use std::time::Instant;

const ROWS: usize = 1_000_000;
const FIELDS: u32 = 32;
const SAMPLES: usize = 15;

pub struct Field;

impl Key for Field {
    const COUNT: KeyCount = KeyCount::Fixed(FIELDS);
}

#[table]
pub struct Account {
    entries: Indexed<Field, u32>,
}

#[calculation]
fn record(account: &mut AccountRow) {
    let row = account.id().row();
    for field in 0..const { FIELDS } {
        account.entries[At::<Field>::new(field)] = row + field + 1;
    }
}

#[model]
fn direct(account: &mut Account) {
    record(&mut account);
}

#[model(Account)]
fn by_cell(id: RowId, accounts: Accounts) {
    let mut account = accounts.claim_at(Ref::new(id.row));
    record(&mut account);
}

#[model(Account)]
fn by_row(id: RowId, accounts: Accounts) {
    let mut account = accounts.claim_row(Ref::new(id.row));
    record(&mut account);
}

fn main() -> Result<()> {
    let device = Device::headless(64)?;
    let world = World::holding(&device, [TableStore::cleared::<Account>(&device, ROWS)]);
    let systems = [
        world.instance(direct),
        world.instance(by_cell),
        world.instance(by_row),
    ];
    println!(
        "{} · {ROWS} rows · {FIELDS} fields · {SAMPLES} samples",
        device.name
    );
    for system in &systems {
        world.clear::<Account>();
        world.launch(std::slice::from_ref(system));
        world.check()?;
        let balances = world.read::<Account>()?;
        for row in 0..ROWS {
            for field in 0..FIELDS {
                assert_eq!(
                    balances.entries(row, field as usize),
                    row as u32 + field + 1
                );
            }
        }
    }
    let mut times = [[0.0; SAMPLES]; 3];
    for trial in 0..SAMPLES {
        for offset in 0..systems.len() {
            let index = (offset + trial) % systems.len();
            device.sync()?;
            let start = Instant::now();
            world.launch(std::slice::from_ref(&systems[index]));
            device.sync()?;
            times[index][trial] = start.elapsed().as_secs_f64() * 1000.0;
        }
    }
    world.check()?;
    let observations = systems
        .iter()
        .zip(&times)
        .map(|(system, elapsed)| bad_econ_diagnostics::Throughput {
            device: &device.name,
            workgroup: device.workgroup(),
            workload: system.spec.name,
            rows: ROWS,
            milliseconds: elapsed,
        })
        .collect::<Vec<_>>();
    bad_econ_diagnostics::Database::default()
        .record(bad_econ_diagnostics::Report::Throughput, &observations)?;
    for (system, mut samples) in systems.iter().zip(times) {
        samples.sort_by(f64::total_cmp);
        println!("{} median {:.3} ms", system.spec.name, samples[SAMPLES / 2]);
    }
    Ok(())
}
