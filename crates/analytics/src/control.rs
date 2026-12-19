use super::kernels::{AnalyticStatus, Overflow};
use anyhow::Result;
use bad_econ_compute::system::AsBufferArg;
pub use bad_econ_compute::{Device, parallel::reduction, storage::layout::MIN_BUFFER_WORDS};
use bad_econ_compute::{gpu::device::WordRange, system::Tiling};
use burn::tensor::{DType, Shape};
use burn_wgpu::CubeTensor;
use cubecl::{
    prelude::{BufferArg, Scalar},
    std::tensor::TensorHandle,
};
use cubek::reduce::ReduceOperation;

pub(super) struct AnalyticControl {
    status: CubeTensor,
    overflow: CubeTensor,
    slots: usize,
}

impl AnalyticControl {
    pub(super) fn new(device: &Device, slots: usize) -> Self {
        let slots = slots.max(1);
        Self {
            status: device.tensor(&[0; MIN_BUFFER_WORDS]),
            overflow: device.tensor(&vec![0; slots.max(MIN_BUFFER_WORDS)]),
            slots,
        }
    }

    pub(super) fn status(&self) -> BufferArg {
        self.status.buffer_arg()
    }

    pub(super) fn overflow(&self, items: usize) -> BufferArg {
        assert!(
            items <= self.slots,
            "analytic overflow cells cover {} items, not {items}",
            self.slots
        );
        self.overflow.buffer_arg()
    }

    pub(super) fn check(&self, device: &Device) -> Result<()> {
        let [folded] = device.read_ranges([WordRange::prefix(&self.folded(device)?, 1)])?;
        Overflow::try_from(folded[0])?.into_result()
    }

    pub(super) fn reported(&self, device: &Device) -> Result<AnalyticStatus> {
        let folded_cells = self.folded(device)?;
        let [folded, status] = device.read_ranges([
            WordRange::prefix(&folded_cells, 1),
            WordRange::prefix(&self.status, 1),
        ])?;
        Overflow::try_from(folded[0])?.into_result()?;
        Ok(AnalyticStatus::reported(status[0]))
    }

    fn folded(&self, device: &Device) -> Result<CubeTensor> {
        reduced(device, &self.overflow, &[self.slots], ReduceOperation::Max)
    }
}

pub(super) fn reduced(
    device: &Device,
    cells: &CubeTensor,
    shape: &[usize],
    operation: ReduceOperation,
) -> Result<CubeTensor> {
    let (element, output) = match cells.dtype {
        DType::F32 => (f32::elem_type_native(), reduction::Reduced::F32),
        _ => (u32::elem_type_native(), reduction::Reduced::U32),
    };
    let input = TensorHandle::new_contiguous(shape, cells.handle.clone(), element);
    let reduction = reduction::reduce(device, &input, 0, operation, output)?;
    Ok(CubeTensor::new_contiguous(
        device.client.clone(),
        device.cube.clone(),
        Shape::from(reduction.shape().to_vec()),
        reduction.handle,
        cells.dtype,
    ))
}

pub(super) fn items(device: &Device, count: usize) -> Tiling {
    Tiling::over(count, device.workgroup())
}

pub(super) fn single() -> Tiling {
    Tiling::over(1, 1)
}
