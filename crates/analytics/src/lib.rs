mod accounts;
mod capabilities;
mod control;
mod device;
mod kernels;
mod model;
mod request;
mod solver;
mod systems;
mod valuation;

pub use accounts::{ComparatorContext, ComparatorReport, Sign, SignedEstimate, SignedTicks};
pub use capabilities::CapabilityEdge;
pub use device::{DeviceOperator, DeviceSolution, DeviceVector};
pub use model::{
    ApproximateValues, Coefficient, ContextVersion, Contraction, Diagnostic, Estimate, Scale,
    SolveBudget, SparseMatrix,
};
pub use request::{
    AnalysisReport, AnalysisRequest, ComparatorRequest, ReproductionRequest, ResearchRequest,
};
pub use valuation::{CapabilityDependencies, CapabilityInputs, ValuationRecord, ValuationRequest};

pub const ANALYTICAL_PROFILE: &str = "CubekF32V2";
