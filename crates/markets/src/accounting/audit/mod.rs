mod histograms;
mod ledgers;
mod metrics;
mod rings;

use crate::*;
use bad_econ_compute::Device;
use bad_econ_core::{system, system::RowId, table::ColumnMarker, world::TableStore};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::Actor,
};
use burn_wgpu::CubeTensor;
pub use rings::RingValidation;

pub struct AuditInput<'a> {
    pub host: EconomyHost<'a>,
    pub ring_mask: Option<&'a CubeTensor>,
    pub rings: RingValidation<'a>,
}

#[derive(Clone)]
pub struct AuditTables {
    metrics: TableStore,
    bins: TableStore,
}

impl AuditTables {
    pub fn new(device: &Device) -> Self {
        Self {
            metrics: metrics::metric_table(device),
            bins: histograms::bin_table(device),
        }
    }

    pub fn summary(&self) -> CubeTensor {
        self.metrics.column(metrics::metric::total::ID)
    }

    pub fn histograms(&self) -> CubeTensor {
        self.bins.column(histograms::histogram_bin::count::ID)
    }

    pub fn summarize(&self, input: AuditInput<'_>) {
        input.host.device().clear(self.bins.owned());
        let host = input
            .rings
            .check(input.host, input.ring_mask)
            .adopting([self.metrics.clone(), self.bins.clone()]);
        host.play()
            .run(ledgers::audit_ledgers)
            .run(metrics::measure_parts)
            .run(metrics::total_metrics)
            .run(histograms::count_households);
    }
}
