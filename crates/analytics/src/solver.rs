use super::ANALYTICAL_PROFILE;
use super::device::DeviceVector;
use super::model::{ApproximateValues, Diagnostic};
use super::tables::*;
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_core::world::World;

pub struct DeviceSolution {
    values: DeviceVector,
    status: AnalyticStatus,
    weighted_error: u64,
    iterations: u32,
}

impl DeviceSolution {
    pub(super) fn reported(world: &World, values: DeviceVector, iterations: u32) -> Result<Self> {
        world.check()?;
        let verdict = world.read::<Verdict>()?;
        Ok(Self {
            values,
            status: verdict.status(0),
            weighted_error: verdict.error(0).ceil() as u64,
            iterations,
        })
    }

    pub fn values(&self) -> Diagnostic<&DeviceVector> {
        self.status.diagnostic(&self.values)
    }

    pub(super) fn available(self) -> Diagnostic<Self> {
        self.status.diagnostic(self)
    }

    pub fn read(&self, device: &Device) -> Result<Diagnostic<ApproximateValues>> {
        self.values().try_map(|values| {
            Ok(ApproximateValues {
                values: values.read(device)?,
                weighted_error: self.weighted_error,
                iterations: self.iterations,
                profile: ANALYTICAL_PROFILE,
            })
        })
    }
}
