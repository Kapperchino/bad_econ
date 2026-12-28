use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    parallel::{ScanHierarchy, scan},
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use bad_econ_domain::{CREW_SEATS, CREW_WORDS, SEAT_WORDS, State};
use cubecl::prelude::*;
use std::time::Instant;

const WIDTH: usize = CREW_SEATS * SEAT_WORDS;

#[derive(CubeType, CubeLaunch)]
struct Employment {
    dense: Words,
    offsets: Words,
    links: Words,
    rows: u32,
    stride: u32,
}

#[system(threads)]
fn measure(input: Config<Employment>, members: Members) {
    let mut jobs = input.value;
    let row = members.item;
    if row < jobs.rows {
        let mut count = 0u32;
        for seat in 0..comptime!(CREW_SEATS as u32) {
            let index = row * comptime!(WIDTH as u32) + seat * comptime!(SEAT_WORDS as u32);
            count += u32::cast_from(jobs.dense.get(index + 1) > 0);
        }
        jobs.offsets.set(row + 1, count);
    }
    if row == 0 {
        jobs.offsets.set(0, 0);
    }
}

#[system(threads)]
fn pack(input: Config<Employment>, members: Members) {
    let mut jobs = input.value;
    let row = members.item;
    if row < jobs.rows {
        let mut next = jobs.offsets.get(row);
        for seat in 0..comptime!(CREW_SEATS as u32) {
            let index = row * comptime!(WIDTH as u32) + seat * comptime!(SEAT_WORDS as u32);
            if jobs.dense.get(index + 1) > 0 {
                for column in 0..comptime!(SEAT_WORDS as u32) {
                    jobs.links
                        .set(column * jobs.stride + next, jobs.dense.get(index + column));
                }
                next += 1;
            }
        }
    }
}

pub(super) fn benchmark(
    device: &Device,
    state: &State,
    occupied: usize,
    overflow: usize,
) -> Result<()> {
    let dense = state
        .crews
        .chunks_exact(CREW_WORDS)
        .enumerate()
        .filter(|(row, _)| state.actors.kind(*row).is_household())
        .flat_map(|(_, words)| &words[..WIDTH])
        .copied()
        .collect::<Vec<_>>();
    let rows = dense.len() / WIDTH;
    let stride = rows
        .checked_mul(overflow)
        .and_then(|n| n.checked_add(occupied))
        .context("overflow capacity exceeds address space")?
        .max(1);
    let capacity = stride
        .checked_mul(SEAT_WORDS)
        .context("too many employment links")?;
    u32::try_from(capacity.max(dense.len()))?;
    let fixed = device.tensor(&dense);
    let offsets = device.empty(ScanHierarchy::new(0, rows + 1, device.workgroup(), 1).end);
    let links = device.empty(capacity);
    let input = || EmploymentLaunch {
        dense: fixed.buffer_arg(),
        offsets: offsets.buffer_arg(),
        links: links.buffer_arg(),
        rows: rows as u32,
        stride: stride as u32,
    };
    let compact = || {
        dispatch(device, measure, Tiling::items(rows), input());
        scan(device, &offsets, 0, rows + 1);
        dispatch(device, pack, Tiling::items(rows), input());
    };
    compact();
    device.sync()?;
    let start = Instant::now();
    let repetitions = 20;
    (0..repetitions).for_each(|_| compact());
    device.sync()?;
    let time = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repetitions);
    let positions = device.read_range(&offsets, 0, rows + 1)?;
    let packed = device.read(&links)?;
    let mut index = 0;
    for (row, seats) in dense.chunks_exact(WIDTH).enumerate() {
        (positions[row] as usize == index)
            .then_some(())
            .context("invalid row offset")?;
        for seat in seats.chunks_exact(SEAT_WORDS).filter(|s| s[1] > 0) {
            let intact = seat
                .iter()
                .enumerate()
                .all(|(i, word)| packed[i * stride + index] == *word);
            intact
                .then_some(())
                .context("employment link changed during packing")?;
            index += 1;
        }
    }
    (positions[rows] as usize == occupied && index == occupied)
        .then_some(())
        .context("employment count changed during packing")?;
    println!("GPU count, scan and pack      {time:.3} ms per pass over {rows} rows");
    println!(
        "Verified {occupied} employment records with {} overflow slots",
        stride - occupied
    );
    Ok(())
}
