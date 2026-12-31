use super::model::Diagnostic;
use anyhow::Result;
use bad_econ_core::model::prelude::*;
use bad_econ_core::{states, table, world::World};

#[states]
pub enum AnalyticStatus {
    Available,
    Inadmissible,
    Unresolved,
    Inapplicable,
}

impl AnalyticStatus {
    pub(super) fn reported(world: &World) -> Result<Self> {
        world.check()?;
        Ok(world.read::<Verdict>()?.status(0))
    }

    pub(super) fn diagnostic<T>(self, value: T) -> Diagnostic<T> {
        match self {
            Self::Available => Diagnostic::Available(value),
            Self::Inadmissible => Diagnostic::Inadmissible,
            Self::Unresolved => Diagnostic::UnresolvedAccuracy,
            Self::Inapplicable => Diagnostic::Inapplicable,
        }
    }
}

#[table]
pub struct Unknown {
    lower: f32,
    upper: f32,
}

#[table]
pub struct Image {
    lower: f32,
    upper: f32,
}

#[table]
pub struct Operand {
    lower: f32,
    upper: f32,
}

#[table]
pub struct Equation {
    weight: f32,
    contracting: bool,
    expanding: bool,
    residual: f32,
}

#[table]
pub struct Verdict {
    status: AnalyticStatus,
    error: f32,
}

#[table]
pub struct Comparison {
    surplus_low: f32,
    surplus_high: f32,
    rate_low: f32,
    rate_high: f32,
}
