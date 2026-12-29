mod histograms;
mod ledgers;
mod metrics;
mod rings;

use crate::*;
use bad_econ_compute::{Device, gpu::ledger::Scope};
use bad_econ_core::{
    system,
    table::{ColumnMarker, TableName},
    world::TableStore,
};
use bad_econ_world::{host::Control, tables::Actor, world::World};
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
    check(world, rings, Measurement::Report);
    world.device.within(
        Scope::Step,
        || "report_histograms".into(),
        || {
            world.clear::<HistogramBin>();
            world.play().run(histograms::count_households);
        },
    );
}

enum Measurement {
    Report,
    Balances,
}

pub fn balances(world: &World, rings: &RingValidation<'_>) {
    check(world, rings, Measurement::Balances);
}

fn check(world: &World, rings: &RingValidation<'_>, measurement: Measurement) {
    world.device.within(
        Scope::Step,
        || "check_ledgers".into(),
        || {
            rings.check(world);
            world.play().run(ledgers::audit_ledgers);
        },
    );
    world.device.within(
        Scope::Step,
        || "sum_accounts".into(),
        || metrics::measure(world, measurement),
    );
}
