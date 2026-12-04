#[cfg(feature = "viewer")]
pub(crate) mod company_report;
mod inspection;
pub(super) mod observation;
mod staples;

use crate::domain::StateColumn;
use crate::simulation::{Simulation, storage::layout::TICK_WORDS};
use burn_wgpu::CubeTensor;
use std::ops::Range;

impl Simulation {
    fn column_words(
        &self,
        column: impl Into<StateColumn>,
        rows: Range<usize>,
    ) -> (&CubeTensor, usize, usize) {
        (
            &self.economy.state,
            (column.into().index() * self.economy.config.state_stride as usize + rows.start)
                * TICK_WORDS,
            rows.len() * TICK_WORDS,
        )
    }
}
