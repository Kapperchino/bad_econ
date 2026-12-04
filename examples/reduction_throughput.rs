use anyhow::{Result, anyhow};
use bad_econ::{
    cli::{Trials, canonical, write_pretty},
    simulation::Device,
};
use clap::Parser;
use cubecl::{features::Plane, ir::UIntKind, prelude::*, std::tensor::TensorHandle};
use cubek::reduce::{
    ReduceDtypes, ReduceStrategy,
    components::instructions::ReduceOperationConfig,
    launch::{RoutineStrategy, VectorizationStrategy},
    routines::{BlueprintStrategy, cube::CubeStrategy, plane::PlaneStrategy, unit::UnitStrategy},
};
use serde::Serialize;
use std::{num::NonZeroU32, path::PathBuf};

#[derive(Parser)]
struct Arguments {
    #[arg(long, default_value = "64")]
    repeats: NonZeroU32,
    #[arg(long, default_value = "3")]
    trials: NonZeroU32,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Clone, Copy, Debug)]
enum Kernel {
    Unit,
    Plane,
    Cube,
    CubePlane,
}

impl Kernel {
    fn strategy(self) -> ReduceStrategy {
        let routine = match self {
            Self::Unit => RoutineStrategy::Unit(BlueprintStrategy::Inferred(UnitStrategy)),
            Self::Plane => RoutineStrategy::Plane(BlueprintStrategy::Inferred(PlaneStrategy {
                independent: false,
            })),
            Self::Cube | Self::CubePlane => {
                RoutineStrategy::Cube(BlueprintStrategy::Inferred(CubeStrategy {
                    use_planes: matches!(self, Self::CubePlane),
                }))
            }
        };
        ReduceStrategy {
            routine,
            vectorization: VectorizationStrategy {
                parallel_output_vectorization: true,
            },
            autotune_level: Default::default(),
        }
    }
}

#[derive(Serialize)]
struct KernelReport<'a> {
    case: &'static str,
    shape: &'a [usize],
    axis: usize,
    dtype: String,
    operation: String,
    device: &'a str,
    kernel: String,
    repeats_per_trial: NonZeroU32,
    milliseconds: Vec<f64>,
}

struct ReductionCase {
    name: &'static str,
    shape: Vec<usize>,
    axis: usize,
    dtypes: ReduceDtypes,
    operation: ReduceOperationConfig,
}

impl ReductionCase {
    fn float(name: &'static str, shape: Vec<usize>, axis: usize) -> Self {
        Self {
            name,
            shape,
            axis,
            dtypes: ReduceDtypes {
                input: f32::elem_type_native(),
                output: f32::elem_type_native(),
                accumulation: f32::elem_type_native(),
            },
            operation: match axis {
                0 => ReduceOperationConfig::Max,
                _ => ReduceOperationConfig::Sum,
            },
        }
    }

    fn integer(name: &'static str, shape: Vec<usize>, dtype: ElemType) -> Self {
        Self {
            name,
            shape,
            axis: 0,
            dtypes: ReduceDtypes {
                input: u32::elem_type_native(),
                output: dtype,
                accumulation: dtype,
            },
            operation: match dtype {
                ElemType::UInt(UIntKind::U64) => ReduceOperationConfig::Sum,
                _ => ReduceOperationConfig::All,
            },
        }
    }

    fn input(&self, device: &Device) -> TensorHandle {
        let elements = self.shape.iter().product::<usize>();
        let handle = match self.dtypes.input {
            ElemType::Float(_) => device
                .client
                .create_from_slice(bytemuck::cast_slice(&vec![1.0f32; elements])),
            _ => device
                .client
                .create_from_slice(bytemuck::cast_slice(&vec![1u32; elements])),
        };
        TensorHandle::new_contiguous(self.shape.clone(), handle, self.dtypes.input)
    }

    fn output(&self, device: &Device) -> TensorHandle {
        let mut shape = self.shape.clone();
        shape[self.axis] = 1;
        let elements = shape.iter().product::<usize>();
        TensorHandle::new_contiguous(
            shape,
            device.client.empty(elements * self.dtypes.output.size()),
            self.dtypes.output,
        )
    }

    fn kernels(&self, device: &Device) -> &'static [Kernel] {
        let plane_support = device
            .client
            .properties()
            .features
            .plane
            .contains(Plane::Ops)
            && self.dtypes.accumulation.size() == 4;
        match plane_support {
            true => &[Kernel::Unit, Kernel::Plane, Kernel::Cube, Kernel::CubePlane],
            false => &[Kernel::Unit, Kernel::Cube],
        }
    }

    fn measure(
        &self,
        device: &Device,
        kernel: Kernel,
        input: &TensorHandle,
        output: &TensorHandle,
        trials: Trials,
    ) -> Result<serde_json::Value> {
        let launch = || {
            cubek::reduce::reduce(
                &device.client,
                input.clone().binding(),
                output.clone().binding(),
                self.axis,
                kernel.strategy(),
                self.operation,
                self.dtypes,
            )
        };
        launch()?;
        self.check(&device.client.read_one(output.handle.clone())?)?;
        launch()?;
        device.sync()?;
        let milliseconds = trials
            .milliseconds_per_repeat(|mut repeats| {
                repeats.try_for_each(|_| -> Result<()> {
                    launch()?;
                    Ok(())
                })?;
                device.sync()
            })
            .collect::<Result<Vec<_>>>()?;
        self.check(&device.client.read_one(output.handle.clone())?)?;
        eprintln!("{} {kernel:?}: {milliseconds:?} ms", self.name);
        canonical(&KernelReport {
            case: self.name,
            shape: &self.shape,
            axis: self.axis,
            dtype: format!("{:?}", self.dtypes),
            operation: format!("{:?}", self.operation),
            device: &device.name,
            kernel: format!("{kernel:?}"),
            repeats_per_trial: trials.repeats,
            milliseconds,
        })
    }

    fn check(&self, bytes: &[u8]) -> Result<()> {
        let expected = match self.operation {
            ReduceOperationConfig::Sum => self.shape[self.axis],
            _ => 1,
        };
        let valid = match self.dtypes.output {
            ElemType::Float(_) => bytemuck::cast_slice::<u8, f32>(bytes)
                .iter()
                .all(|&value| value == expected as f32),
            ElemType::UInt(UIntKind::U64) => bytemuck::cast_slice::<u8, u64>(bytes)
                .iter()
                .all(|&value| value == expected as u64),
            _ => bytemuck::cast_slice::<u8, u32>(bytes)
                .iter()
                .all(|&value| value == expected as u32),
        };
        match valid {
            true => Ok(()),
            false => Err(anyhow!("{} reduction result is incorrect", self.name)),
        }
    }
}

fn main() -> Result<()> {
    let args = Arguments::parse();
    let device = Device::headless(64)?;
    let cases = [
        ReductionCase::integer("population", vec![1024, 8], u64::elem_type_native()),
        ReductionCase::integer("research-small", vec![257, 21, 2], u64::elem_type_native()),
        ReductionCase::integer(
            "research-large",
            vec![16384, 21, 2],
            u64::elem_type_native(),
        ),
        ReductionCase::integer("certificate-small", vec![16, 2], u32::elem_type_native()),
        ReductionCase::integer("certificate-medium", vec![128, 2], u32::elem_type_native()),
        ReductionCase::integer("certificate-large", vec![4097, 2], u32::elem_type_native()),
        ReductionCase::float("maximum-small", vec![16], 0),
        ReductionCase::float("maximum-medium", vec![128], 0),
        ReductionCase::float("maximum-large", vec![4097], 0),
        ReductionCase::float("maximum-million", vec![1_000_001], 0),
        ReductionCase::float("rows-small", vec![2, 16, 16], 2),
        ReductionCase::float("rows-medium", vec![2, 128, 128], 2),
        ReductionCase::float("rows-large", vec![2, 512, 512], 2),
        ReductionCase::float("rows-tail", vec![2, 257, 127], 2),
        ReductionCase::float("rows-thousand", vec![2, 1024, 1024], 2),
    ];
    let trials = Trials {
        trials: args.trials,
        repeats: args.repeats,
    };
    cases
        .iter()
        .try_fold(Vec::new(), |reports, case| -> Result<_> {
            let input = case.input(&device);
            let output = case.output(&device);
            case.kernels(&device)
                .iter()
                .try_fold(reports, |mut reports, &kernel| -> Result<_> {
                    reports.push(case.measure(&device, kernel, &input, &output, trials)?);
                    write_pretty(&args.output, &reports)?;
                    Ok(reports)
                })
        })
        .map(drop)
}
