use super::*;
use crate::simulation::{
    pass::GpuPass,
    system::{Pipeline, gpu_passes},
};
use cubecl::prelude::*;
use systems::{WidthLaunch, launch_widest};

pub(super) struct IterationBuffers {
    pub current: CubeTensor,
    pub next: CubeTensor,
}

impl IterationBuffers {
    pub fn new(device: &Device, initial: &DeviceVector) -> Self {
        let current = tensor::empty(device, [2, initial.length, 1]);
        if initial.length > 0 {
            tensor::copy(
                device,
                &tensor::reshape(&initial.data, [2, initial.length, 1]),
                &current,
            );
        }
        Self {
            current,
            next: tensor::empty(device, [2, initial.length, 1]),
        }
    }

    pub fn step(
        &self,
        device: &Device,
        operator: &DeviceOperator,
        rhs: &DeviceVector,
        control: &CubeTensor,
    ) -> Result<()> {
        tensor::matmul(device, &operator.matrix.data, &self.current, &self.next)?;
        launch_widest(
            device,
            self.next.meta.num_elements(),
            &Update {
                values: &self.next,
                rhs: &rhs.data,
                control,
                scale: operator.matrix.scale.units(),
            },
        );
        Ok(())
    }

    pub fn advance(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

struct Update<'a> {
    values: &'a CubeTensor,
    rhs: &'a CubeTensor,
    control: &'a CubeTensor,
    scale: f32,
}

impl WidthLaunch for Update<'_> {
    fn launch_width<N: Size>(&self, device: &Device) {
        let length = self.values.meta.num_elements();
        if length > 0 {
            IterationUpdate::<N>::launch_elements(
                device,
                length / N::value(),
                IterationInputLaunch {
                    values: self.values.buffer_arg(),
                    rhs: self.rhs.buffer_arg(),
                    control: self.control.buffer_arg(),
                    scale: self.scale,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct IterationInput<N: Size> {
    values: Box<[Vector<f32, N>]>,
    rhs: Box<[Vector<f32, N>]>,
    control: Box<[Atomic<u32>]>,
    scale: f32,
}

#[derive(CubeType)]
struct RescaledIterate<N: Size> {
    buffers: IterationInput<N>,
    value: Vector<f32, N>,
}

type IterationUpdate<N> = Pipeline<IterationInput<N>, gpu_passes![RescaleIterate, AddForcing]>;
struct RescaleIterate;
struct AddForcing;

#[cube]
impl<N: Size> GpuPass<IterationInput<N>> for RescaleIterate {
    type Output = RescaledIterate<N>;

    fn execute(input: IterationInput<N>) -> RescaledIterate<N> {
        let mut value = Vector::<f32, N>::new(0.0);
        if ABSOLUTE_POS < input.values.len() {
            value = kernels::checked_vector(
                input.values[ABSOLUTE_POS] / Vector::new(input.scale),
                &input.control,
            );
        }
        RescaledIterate::<N> {
            buffers: input,
            value,
        }
    }
}

#[cube]
impl<N: Size> GpuPass<RescaledIterate<N>> for AddForcing {
    type Output = ();

    fn execute(mut input: RescaledIterate<N>) {
        if ABSOLUTE_POS < input.buffers.values.len() {
            input.buffers.values[ABSOLUTE_POS] = kernels::checked_vector(
                input.value + input.buffers.rhs[ABSOLUTE_POS],
                &input.buffers.control,
            );
        }
    }
}
