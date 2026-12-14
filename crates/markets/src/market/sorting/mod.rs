use super::orders;
use crate::{
    configuration::HomeProduction,
    parameters::EconomyParameters,
    scratch::{self, ScratchRegion},
};
use bad_econ_compute::parallel::crew::{DIGIT_BITS, PairPass, RowSorter, one_crew};
use bad_econ_compute::{
    Device, parallel,
    storage::{flags::CONSTRUCTED_EVENTS_WORD, tiles::Words, words::ceildiv},
    system::{AsBufferArg, ITEMS, Members, Partitioning, Tiling},
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use bad_econ_domain::{Good, Market};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKeys {
    Actors,
    Firms { households: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Radix {
    Nibble,
    Byte,
}

impl Radix {
    fn for_count(count: u32) -> Self {
        match count {
            65_536.. => Self::Byte,
            _ => Self::Nibble,
        }
    }

    fn bits(self) -> u32 {
        match self {
            Self::Nibble => 4,
            Self::Byte => 8,
        }
    }

    fn layout(self, device: &Device) -> parallel::HistogramLayout {
        parallel::HistogramLayout {
            bins: 1u32 << self.bits(),
            source_workgroup: match self {
                Self::Nibble => device.workgroup(),
                _ => 256,
            },
        }
    }
}

impl SortKeys {
    pub fn for_market(market: Market, households: u32, home_production: HomeProduction) -> Self {
        match market {
            Market::Labor => Self::Firms { households },
            Market::Input(Good::Grain) | Market::Consumer(Good::Grain)
                if home_production == HomeProduction::Available =>
            {
                Self::Actors
            }
            Market::Input(Good::Bread)
            | Market::Consumer(Good::Bread)
            | Market::Household
            | Market::Payroll => Self::Actors,
            Market::Input(_) | Market::Consumer(_) => Self::Firms { households },
        }
    }

    fn base(self) -> u32 {
        match self {
            Self::Actors => 0,
            Self::Firms { households } => households,
        }
    }

    fn span(self, count: u32) -> u32 {
        count.saturating_sub(self.base())
    }
}

#[derive(Clone, Copy)]
struct SortPlan {
    count: u32,
    source: u32,
    keys: SortKeys,
    radix: Radix,
}

impl SortPlan {
    fn with_radix(parameters: &EconomyParameters, keys: SortKeys, radix: Radix) -> Self {
        Self {
            count: parameters.count,
            source: parameters.sort_source,
            keys,
            radix,
        }
    }

    fn output(self) -> u32 {
        match (self.keys.span(self.count).max(1).ilog2() + 1).div_ceil(self.radix.bits()) % 2 {
            0 => self.source,
            _ => scratch::alternate_source(self.source, self.count),
        }
    }
}

#[cube]
pub fn preceding(slot: u32) -> usize {
    (max(slot, 1) - 1) as usize
}

pub fn sort_keys(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    parameters: &EconomyParameters,
    keys: SortKeys,
    bound: OrderBound,
) -> u32 {
    match bound {
        OrderBound::Few => {
            let output = sort_few(device, scratch, control, parameters, keys);
            prepare_native_dispatch(device, control, dispatches, parameters.count as usize);
            output
        }
        OrderBound::Market => sort_market(device, scratch, control, dispatches, parameters, keys),
    }
}

const FEW_ORDERS: usize = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderBound {
    Few,
    Market,
}

impl OrderBound {
    pub fn new(orders: usize) -> Self {
        match orders {
            ..=FEW_ORDERS => Self::Few,
            _ => Self::Market,
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct FewOrdersInput {
    scratch: Words,
    control: Box<[u32]>,
    count: u32,
    first: u32,
    second: u32,
    key_base: u32,
    passes: u32,
}

#[system(threads)]
fn sort_few_orders(input: Config<FewOrdersInput>, members: Members) {
    let mut input = input.value;
    if orders::faults_clear(&input.control) {
        let active = input.control[CONSTRUCTED_EVENTS_WORD];
        let mut sorter = RowSorter::idle();
        for pass in 0..input.passes {
            let source = select(pass % 2 == 0, input.first, input.second);
            let target = select(pass % 2 == 0, input.second, input.first);
            sorter.carry(
                &mut input.scratch,
                input.key_base,
                PairPass {
                    keys: source,
                    values: source + input.count,
                    target_keys: target,
                    target_values: target + input.count,
                    count: active,
                    shift: pass * DIGIT_BITS,
                },
                &members,
            );
        }
    }
}

fn sort_few(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    parameters: &EconomyParameters,
    keys: SortKeys,
) -> u32 {
    let key_bits = keys.span(parameters.count).max(1).ilog2() + 1;
    let passes = key_bits.div_ceil(DIGIT_BITS);
    let alternate = scratch::alternate_source(parameters.sort_source, parameters.count);
    dispatch::<_, FewOrdersInput>(device, sort_few_orders, one_crew(), |_| {
        FewOrdersInputLaunch {
            scratch: scratch.buffer_arg(),
            control: control.buffer_arg(),
            count: parameters.count,
            first: parameters.sort_source,
            second: alternate,
            key_base: keys.base(),
            passes,
        }
    });
    match passes % 2 {
        0 => parameters.sort_source,
        _ => alternate,
    }
}

fn prepare_native_dispatch(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    count: usize,
) {
    let native = Radix::Nibble.layout(device);
    let bound = native.bins as usize * count.div_ceil(native.source_workgroup as usize);
    let span = device.workgroup() * parallel::ActiveScanTile::new(device, bound).items();
    prepare_sort_dispatch(device, control, dispatches, native, span);
}

fn sort_market(
    device: &Device,
    scratch: &CubeTensor,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    parameters: &EconomyParameters,
    keys: SortKeys,
) -> u32 {
    let radix = Radix::for_count(parameters.count);
    let output = SortPlan::with_radix(parameters, keys, radix).output();
    let histogram_dispatch = parallel::HistogramDispatch {
        buffer: dispatches,
        slot: orders::HISTOGRAM_DISPATCH,
    };
    let mut parameters = *parameters;
    let count = parameters.count as usize;
    let capacity = match parameters.sort_count {
        0 => count,
        sorted => sorted as usize,
    };
    let key_span = keys.span(parameters.count).max(1);
    let key_bits = key_span.ilog2() + 1;
    for shift in (0..key_bits).step_by(radix.bits() as usize) {
        let bits = match radix {
            Radix::Byte => radix.bits().min(key_bits - shift),
            _ => radix.bits(),
        };
        let full_bins = 1u32 << bits;
        let bins = match radix {
            Radix::Byte => {
                full_bins.min(full_bins.min(key_span.div_ceil(1u32 << shift)).div_ceil(16) * 16)
            }
            _ => full_bins,
        };
        let layout = parallel::HistogramLayout {
            bins,
            source_workgroup: radix.layout(device).source_workgroup,
        };
        let histogram_count =
            layout.bins as usize * capacity.div_ceil(layout.source_workgroup as usize);
        let histogram_items = parallel::ActiveScanTile::new(device, histogram_count).items();
        let histogram_span = device.workgroup() * histogram_items;
        if shift == 0 || bins != (1u32 << radix.bits()) {
            prepare_sort_dispatch(device, control, dispatches, layout, histogram_span);
        }
        parameters.sort_width = shift;
        let launch = |stage| {
            let groups = capacity.div_ceil(layout.source_workgroup as usize);
            dispatch::<_, SortInput>(
                device,
                radix_sort_orders,
                Tiling::whole(
                    ITEMS,
                    groups * layout.source_workgroup as usize,
                    layout.source_workgroup,
                )
                .indirect(dispatches, orders::SORT_DISPATCH),
                |_| SortInputLaunch {
                    scratch: scratch.buffer_arg(),
                    control: control.buffer_arg(),
                    parameters: parameters.launch(),
                    stage,
                    digit_bits: bits,
                    histogram_span,
                    histogram_bound: histogram_count as u32,
                    histogram_bins: bins,
                    key_base: keys.base(),
                },
            );
        };
        launch(SortStage::Local);
        match radix {
            Radix::Nibble => parallel::scan_active(
                device,
                scratch,
                ScratchRegion::Totals.start(count),
                histogram_count,
                control,
                histogram_dispatch,
            ),
            _ => parallel::scan_histogram(
                device,
                scratch,
                ScratchRegion::Totals.start(count),
                histogram_count,
                control,
                histogram_dispatch,
                layout,
            ),
        }
        launch(SortStage::Scatter);
        parameters.sort_source =
            scratch::alternate_source(parameters.sort_source, parameters.count);
    }
    if radix != Radix::Nibble {
        prepare_native_dispatch(device, control, dispatches, count);
    }
    output
}

#[derive(CubeType, CubeLaunch)]
struct SortDispatchInput {
    control: Box<[u32]>,
    dispatches: Words,
    bins: u32,
    #[cube(comptime)]
    source_workgroup: u32,
    #[cube(comptime)]
    histogram_span: u32,
}

#[system(raw)]
fn plan_sort_dispatch(input: Config<SortDispatchInput>, space: &Partitioning) {
    let mut input = input.value;
    for group in space {
        for _unit in &group {
            let active = input.control[CONSTRUCTED_EVENTS_WORD];
            let groups = ceildiv(active, comptime!(input.source_workgroup));
            orders::store_dispatch(
                &mut input.dispatches,
                comptime!(orders::SORT_DISPATCH),
                groups,
            );
            orders::store_histogram_dispatches(
                &mut input.dispatches,
                input.bins * groups,
                comptime!(input.histogram_span),
            );
        }
    }
}

fn prepare_sort_dispatch(
    device: &Device,
    control: &CubeTensor,
    dispatches: &CubeTensor,
    layout: parallel::HistogramLayout,
    histogram_span: u32,
) {
    dispatch::<_, SortDispatchInput>(
        device,
        plan_sort_dispatch,
        Tiling::whole(ITEMS, 1, 1),
        |_| SortDispatchInputLaunch {
            control: control.buffer_arg(),
            dispatches: dispatches.buffer_arg(),
            bins: layout.bins,
            source_workgroup: layout.source_workgroup,
            histogram_span,
        },
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SortStage {
    Local,
    Scatter,
}

#[derive(CubeType, CubeLaunch)]
struct SortInput {
    scratch: Words,
    control: Box<[u32]>,
    parameters: EconomyParameters,
    #[cube(comptime)]
    stage: SortStage,
    #[cube(comptime)]
    digit_bits: u32,
    #[cube(comptime)]
    histogram_span: u32,
    histogram_bound: u32,
    histogram_bins: u32,
    key_base: u32,
}

#[system(raw)]
fn radix_sort_orders(input: Config<SortInput>, space: &Partitioning) {
    let mut input = input.value;
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            if orders::faults_clear(&input.control) {
                let size = orders::RadixPassSize::new(&input.control, &members);
                input.sort(members.item, &size, &members);
            }
        }
    }
}

#[cube]
impl SortInput {
    fn sort(&mut self, id: u32, size: &orders::RadixPassSize, members: &Members) {
        match comptime!(self.stage) {
            SortStage::Local => orders::radix_local_digits(
                &mut self.scratch,
                size,
                &self.parameters,
                id,
                self.key_base,
                comptime!(self.digit_bits),
                self.histogram_bins,
                members,
            ),
            SortStage::Scatter => orders::radix_scatter_digits(
                &mut self.scratch,
                size,
                &self.parameters,
                id,
                self.key_base,
                comptime!(self.digit_bits),
                comptime!(self.histogram_span),
                self.histogram_bound,
                members,
            ),
        }
    }
}
