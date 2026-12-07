use anyhow::{Result, anyhow};
use bad_econ::simulation::analytics::{Diagnostic, Interval};

pub fn available<T>(value: Diagnostic<T>) -> Result<T> {
    match value {
        Diagnostic::Available(value) => Ok(value),
        _ => Err(anyhow!("expected available analytical diagnostic")),
    }
}

pub fn assert_close(actual: f64, expected: f64) {
    let tolerance = 1.0 + 8.0 * f64::from(f32::EPSILON) * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} differs from {expected} by more than {tolerance}"
    );
}

pub fn assert_ticks(actual: &[Interval], expected: &[u64]) {
    assert_eq!(actual.len(), expected.len());
    for (interval, &ticks) in actual.iter().zip(expected) {
        assert!(interval.lower <= interval.upper);
        assert_close(interval.lower as f64, ticks as f64);
        assert_close(interval.upper as f64, ticks as f64);
    }
}
