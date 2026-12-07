use super::accounts::DeviceAccounts;
use super::capabilities::{CapabilityEdge, CapabilityGraph};
use super::device::DeviceVector;
use super::model::{ContextVersion, Diagnostic, Estimate, SparseMatrix};
use super::request::AnalysisRequest;
use crate::simulation::Device;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValuationRequest {
    pub activities: Vec<usize>,
    #[serde(default)]
    pub capabilities: Option<CapabilityInputs>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityInputs {
    pub labels: Vec<u32>,
    pub dependencies: CapabilityDependencies,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum CapabilityDependencies {
    InputSupport,
    Declared(Vec<CapabilityEdge>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ValuationRecord {
    pub context: ContextVersion,
    pub activity: usize,
    pub scale: u32,
    pub occupational_hours: Diagnostic<Vec<Estimate>>,
    pub supporting_capabilities: Diagnostic<u32>,
}

impl CapabilityInputs {
    fn closure(&self, device: &Device, goods: &SparseMatrix) -> Result<Vec<u32>> {
        let edges = match &self.dependencies {
            CapabilityDependencies::InputSupport => goods
                .entries()
                .iter()
                .filter(|entry| entry.numerator > 0)
                .map(|entry| CapabilityEdge {
                    prerequisite: entry.row as u32,
                    dependent: entry.column as u32,
                })
                .collect(),
            CapabilityDependencies::Declared(edges) => edges.clone(),
        };
        CapabilityGraph::new(goods.rows(), edges)?
            .closure(device, &self.labels)?
            .download(device)
    }
}

impl ValuationRequest {
    pub(super) fn records(
        &self,
        device: &Device,
        analysis: &AnalysisRequest,
        account: &DeviceAccounts,
    ) -> Result<Vec<ValuationRecord>> {
        let activities = self.activities.iter().copied().collect::<BTreeSet<_>>();
        (activities.len() == self.activities.len()
            && activities
                .iter()
                .all(|&activity| activity < analysis.goods.rows()))
        .then_some(())
        .context("valuation activities must be distinct goods indices")?;
        let capabilities = self
            .capabilities
            .as_ref()
            .map(|inputs| inputs.closure(device, &analysis.goods))
            .transpose()?;
        self.activities
            .iter()
            .map(|&activity| {
                let solution = account.goods_requirements(
                    device,
                    &DeviceVector::basis(
                        device,
                        analysis.goods.rows(),
                        activity,
                        u64::from(analysis.scale.get()),
                    )?,
                    &analysis.goods_certificate,
                    analysis.budget,
                )?;
                let occupational_hours = solution.values(device)?.try_map(|requirements| {
                    account
                        .occupational_hours(device, requirements)?
                        .read(device)
                })?;
                Ok(ValuationRecord {
                    context: analysis.context,
                    activity,
                    scale: analysis.scale.get(),
                    occupational_hours,
                    supporting_capabilities: match &capabilities {
                        Some(labels) => Diagnostic::Available(labels[activity]),
                        None => Diagnostic::MissingData,
                    },
                })
            })
            .collect()
    }
}
