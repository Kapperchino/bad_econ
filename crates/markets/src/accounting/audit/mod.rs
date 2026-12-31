mod histograms;
mod ledgers;
mod metrics;
mod rings;

use crate::*;
use bad_econ_core::{
    Buffer, Device,
    table::{ColumnMarker, TableName},
    world::{SummaryMode, TableStore},
};
use bad_econ_world::{host::Control, tables::Actor, world::World};
use histograms::{HistogramBin, histogram_bin};
use metrics::{Metric, metric};
pub use rings::{RingValidation, Suspect};

pub fn tables(device: &Device) -> [TableStore; 2] {
    [metrics::metric_table(device), histograms::bin_table(device)]
}

pub fn summary(world: &World) -> Buffer {
    world.table(Metric::NAME).column(metric::total::ID)
}

pub fn histograms(world: &World) -> Buffer {
    world
        .table(HistogramBin::NAME)
        .column(histogram_bin::count::ID)
}

pub fn summarize(world: &World, rings: &RingValidation<'_>) {
    check(world, rings, SummaryMode::Report);
    world.steps().run("report_histograms", || {
        world.clear::<HistogramBin>();
        world.play().run(histograms::count_households);
    });
}

pub fn balances(world: &World, rings: &RingValidation<'_>) {
    check(world, rings, SummaryMode::Incremental);
}

fn check(world: &World, rings: &RingValidation<'_>, measurement: SummaryMode) {
    let steps = world.steps();
    let audited = steps.run("check_ledgers", || ledgers::Audited::collect(world, rings));
    steps.run("sum_accounts", || metrics::measure(audited, measurement));
}
