use anyhow::{Context, Result};
use bad_econ_core::{Device, parallel::packing::RecordLayout};
use bad_econ_domain::{CREW_SEATS, CREW_WORDS, SEAT_WORDS, State};
use std::time::Instant;

const WIDTH: usize = CREW_SEATS * SEAT_WORDS;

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
    let layout = RecordLayout {
        slots: CREW_SEATS,
        words: SEAT_WORDS,
        presence: 1,
    };
    let packing = layout.prepare(device, &dense, overflow)?;
    let compact = || packing.run();
    compact();
    device.sync()?;
    let start = Instant::now();
    let repetitions = 20;
    (0..repetitions).for_each(|_| compact());
    device.sync()?;
    let time = start.elapsed().as_secs_f64() * 1000.0 / f64::from(repetitions);
    let positions = packing.offsets()?;
    let packed = packing.columns()?;
    let stride = packing.capacity();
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
    bad_econ::diagnostics::Throughput {
        device: &device.name,
        workgroup: device.workgroup(),
        workload: "crew_packing",
        rows,
        milliseconds: &[time],
    }
    .record()?;
    println!("GPU count, scan and pack      {time:.3} ms per pass over {rows} rows");
    println!(
        "Verified {occupied} employment records with {} overflow slots",
        stride - occupied
    );
    Ok(())
}
