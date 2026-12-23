use anyhow::{Result, anyhow};
use bad_econ_analytics::{Diagnostic, Estimate};

pub fn available<T>(value: Diagnostic<T>) -> Result<T> {
    match value {
        Diagnostic::Available(value) => Ok(value),
        _ => Err(anyhow!("expected available analytical diagnostic")),
    }
}

pub fn exact(ticks: u64) -> Estimate {
    Estimate {
        low: ticks,
        high: ticks,
    }
}

pub fn assert_close(actual: f64, expected: f64) {
    let tolerance = 1.0 + 8.0 * f64::from(f32::EPSILON) * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} differs from {expected} by more than {tolerance}"
    );
}

pub fn assert_ticks(actual: &[Estimate], expected: &[u64]) {
    assert_eq!(actual.len(), expected.len());
    for (estimate, &ticks) in actual.iter().zip(expected) {
        assert!(estimate.low <= estimate.high);
        assert_close(estimate.low as f64, ticks as f64);
        assert_close(estimate.high as f64, ticks as f64);
    }
}
