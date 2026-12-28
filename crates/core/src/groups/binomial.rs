use bad_econ_compute::gpu::random::mix;
use cubecl::prelude::*;

const STRIDE: u32 = 0x9e37_79b9;

#[cube]
fn uniform(word: u32) -> f32 {
    (f32::cast_from(word >> 9u32) + 0.5f32) / 8_388_608.0f32
}

#[cube]
fn sparse(n: u32, p: f32, seed: u32) -> u32 {
    let log_failure = select(
        p < 0.001f32,
        -p * (1.0f32 + p * (0.5f32 + p / 3.0f32)),
        (1.0f32 - p).ln(),
    );
    let mut draw = seed;
    let mut remaining = n;
    let mut successes = 0u32;
    while remaining > 0 {
        let gap = uniform(draw).ln() / log_failure;
        let missed = min(
            remaining,
            u32::cast_from(min(gap, f32::cast_from(remaining))),
        );
        let hit = u32::cast_from(missed < remaining);
        successes += hit;
        remaining -= missed + hit;
        draw = mix(draw + comptime!(STRIDE));
    }
    successes
}

#[cube]
fn correction(value: f32) -> f32 {
    let x = value + 1.0f32;
    let square = x * x;
    (1.0f32 / 12.0f32 - (1.0f32 / 360.0f32 - 1.0f32 / (1260.0f32 * square)) / square) / x
}

#[cube]
fn log_change(delta: f32) -> f32 {
    let term = delta / (2.0f32 + delta);
    let square = term * term;
    let series = 2.0f32 * term * (1.0f32 + square * (1.0f32 / 3.0f32 + square / 5.0f32));
    select(delta.abs() < 0.1f32, series, (1.0f32 + delta).ln())
}

#[cube]
fn log_ratio(n: f32, p: f32, k: f32, mode: f32) -> f32 {
    let r = p / (1.0f32 - p);
    let to = n - k + 1.0f32;
    let delta = k - mode;
    (mode + 0.5f32) * log_change(-delta / (k + 1.0f32))
        + (n - mode + 0.5f32) * log_change(delta / to)
        + delta * (r * to / (k + 1.0f32)).ln()
        + correction(mode)
        + correction(n - mode)
        - correction(k)
        - correction(n - k)
}

#[cube]
fn transformed_rejection(n: u32, p: f32, seed: u32) -> u32 {
    let size = f32::cast_from(n);
    let mean = size * p;
    let deviation = (mean * (1.0f32 - p)).sqrt();
    let b = 1.15f32 + 2.53f32 * deviation;
    let a = -0.0873f32 + 0.0248f32 * b + 0.01f32 * p;
    let alpha = (2.83f32 + 5.1f32 / b) * deviation;
    let squeeze = 0.92f32 - 4.2f32 / b;
    let mode = ((size + 1.0f32) * p).floor();
    let mut attempt = 0u32;
    let mut chosen = 0u32;
    let mut searching = true;
    while searching {
        let draw = mix(seed + attempt * comptime!(STRIDE));
        let u = uniform(draw) - 0.5f32;
        let v = uniform(mix(draw + comptime!(STRIDE)));
        let span = 0.5f32 - u.abs();
        let k = ((2.0f32 * a / span + b) * u + mean + 0.5f32).floor();
        if k >= 0.0f32 && k <= size {
            let easy = span >= 0.07f32 && v <= squeeze;
            let bound = (v * alpha / (a / (span * span) + b)).ln();
            searching = !easy && bound > log_ratio(size, p, k, mode);
            chosen = min(n, u32::cast_from(k));
        }
        attempt += 1;
    }
    chosen
}

#[cube]
pub fn sample(n: u32, odds: u64, scale: u64, seed: u32) -> u32 {
    let chance = min(odds, scale);
    let rare = min(chance, scale - chance);
    let mut events = 0u32;
    if rare > 0 && n > 0 {
        let p = f32::cast_from(rare) / f32::cast_from(scale);
        if f32::cast_from(n) * p < 10.0f32 {
            events = sparse(n, p, seed);
        } else {
            events = transformed_rejection(n, p, seed);
        }
    }
    select(chance == rare, events, n - events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, table, testing::run_cases};

    const DRAWS: u32 = 32_768;

    #[table]
    pub struct Population {
        seed: u32,
        rare: u32,
        migrants: u32,
        crowded: u32,
        staying: u32,
        certain: u32,
        impossible: u32,
    }

    #[system(over = Population)]
    fn migrate(mut population: PopulationRow) {
        let seed = mix(population.seed());
        population.set_rare(sample(10_000, 1, 10_000, seed));
        population.set_crowded(sample(1_000_000_000, 1, 10_000, seed));
        population.set_migrants(sample(10_000, 2, 100, seed));
        population.set_staying(sample(10_000, 98, 100, seed));
        population.set_certain(sample(10_000, 100, 100, seed));
        population.set_impossible(sample(10_000, 0, 100, seed));
    }

    #[test]
    fn independent_events_retain_binomial_variance_on_gpu() -> Result<()> {
        let draws = run_cases::<Population, _>(
            &device(64)?,
            0..DRAWS,
            |table, row, seed| table.set_seed(row, seed),
            migrate,
        )?;
        for row in 0..DRAWS as usize {
            assert_eq!(draws.migrants(row) + draws.staying(row), 10_000);
            assert_eq!(draws.certain(row), 10_000);
            assert_eq!(draws.impossible(row), 0);
        }
        let moments = |read: &dyn Fn(usize) -> u32, mean: f64, variance: f64| {
            let samples = || (0..DRAWS as usize).map(|row| f64::from(read(row)));
            let average = samples().sum::<f64>() / f64::from(DRAWS);
            let spread = samples().map(|x| (x - average).powi(2)).sum::<f64>() / f64::from(DRAWS);
            assert!(
                (average - mean).abs() < 5.0 * (variance / f64::from(DRAWS)).sqrt(),
                "{average}"
            );
            assert!((spread / variance - 1.0).abs() < 0.05, "{spread}");
        };
        moments(&|row| draws.rare(row), 1.0, 0.9999);
        moments(&|row| draws.migrants(row), 200.0, 196.0);
        moments(&|row| draws.crowded(row), 100_000.0, 99_990.0);
        Ok(())
    }
}
