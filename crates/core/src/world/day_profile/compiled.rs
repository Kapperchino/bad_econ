use super::{figures::Milliseconds, location::Location};
use bad_econ_compute::gpu::{ledger::Doing, tracing::Trace};
use bad_econ_timing::{Effort, Span};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compiled {
    pub kernel: String,
    pub system: Option<String>,
    pub place: Location,
    pub effort: Effort,
    pub span: Span,
}

impl Compiled {
    pub(super) fn all(trace: &Trace) -> Vec<Self> {
        trace
            .traced
            .compilations
            .iter()
            .map(|made| Self {
                kernel: made.kernel.clone(),
                system: trace.entry(made.tag).and_then(|entry| match &entry.doing {
                    Doing::Launch { system, .. } => Some(system.clone()),
                    Doing::Scope { .. } | Doing::Transfer(_) => None,
                }),
                place: Location::of(trace, made.tag),
                effort: made.effort,
                span: made.span,
            })
            .collect()
    }

    pub(super) fn name(&self) -> String {
        let doing = match self.effort {
            Effort::Translating => "translating",
            Effort::Building => "building",
            Effort::Loading => "loading",
        };
        format!("{doing} {}", self.system.as_deref().unwrap_or(&self.kernel))
    }
}

impl fmt::Display for Compiled {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:>9} ms  {}, in {}",
            Milliseconds(self.span.nanoseconds()),
            self.name(),
            self.place.clone().any_day(),
        )
    }
}
