mod histograms;
mod ledgers;
mod metrics;
mod rings;

use crate::*;
use bad_econ_compute::Device;
use bad_econ_core::{
    system,
    system::RowId,
    table::{ColumnMarker, TableName},
    world::TableStore,
};
use bad_econ_world::{
    host::{Books, Control},
    tables::Actor,
    world::World,
};
use burn_wgpu::CubeTensor;
use histograms::{HistogramBin, histogram_bin};
use metrics::{Metric, metric};
pub use rings::{RingValidation, Suspect};

pub fn tables(device: &Device) -> [TableStore; 2] {
    [metrics::metric_table(device), histograms::bin_table(device)]
}

pub fn summary(world: &World) -> CubeTensor {
    world.table(Metric::NAME).column(metric::total::ID)
}

pub fn histograms(world: &World) -> CubeTensor {
    world
        .table(HistogramBin::NAME)
        .column(histogram_bin::count::ID)
}

pub fn summarize(world: &World, rings: &RingValidation<'_>) {
    world.device.clear(world.table(HistogramBin::NAME).owned());
    rings.check(world);
    world
        .play()
        .run(ledgers::audit_ledgers)
        .run(metrics::measure_parts)
        .run(metrics::total_metrics)
        .run(histograms::count_households);
}
