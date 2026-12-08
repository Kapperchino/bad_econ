use super::kernels::{AnalyticStatus, BOUNDS, Overflow};
use anyhow::Result;
use bad_econ_compute::system::{BOUND, ITEM, WORD};
pub use bad_econ_compute::{Device, parallel::reduction, storage::layout::MIN_BUFFER_WORDS};
use bad_econ_compute::{
    gpu::device::WordRange,
    system::{Binder, Tiling},
};
use burn::tensor::{DType, Shape};
use burn_wgpu::CubeTensor;
use cubecl::tile::{Dimension, TileTensorLaunch};
use cubecl::{prelude::Scalar, std::tensor::TensorHandle};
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

    pub(super) fn status(&self, binder: &Binder<'_>) -> TileTensorLaunch {
        binder.bind(&self.status, &[WORD], &[1])
    }

    pub(super) fn overflow(&self, binder: &Binder<'_>, items: usize) -> TileTensorLaunch {
        assert!(
            items <= self.slots,
            "analytic overflow cells cover {} items, not {items}",
            self.slots
        );
        binder.bind(&self.overflow, &[ITEM], &[items])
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
        let cells = TensorHandle::new_contiguous(
            [self.slots],
            self.overflow.handle.clone(),
            u32::elem_type_native(),
        );
        Ok(reduced(
            device,
            reduction::reduce(
                device,
                &cells,
                0,
                ReduceOperation::Max,
                reduction::Reduced::U32,
            )?,
            DType::U32,
        ))
    }
}

pub(super) fn reduced(device: &Device, reduction: TensorHandle, dtype: DType) -> CubeTensor {
    CubeTensor::new_contiguous(
        device.client.clone(),
        device.cube.clone(),
        Shape::from(reduction.shape().to_vec()),
        reduction.handle,
        dtype,
    )
}

pub(super) fn items(device: &Device, count: usize) -> Tiling {
    Tiling::over(ITEM, count, device.workgroup()).axis(BOUND, BOUNDS)
}

pub(super) fn single() -> Tiling {
    Tiling::over(ITEM, 1, 1).axis(BOUND, BOUNDS)
}

pub(super) fn intervals(
    binder: &Binder<'_>,
    data: &CubeTensor,
    dimension: Dimension,
    length: usize,
) -> TileTensorLaunch {
    binder.bind_as::<f32>(data, &[BOUND, dimension], &[BOUNDS, length])
}
