use super::control::{AnalyticControl, intervals, single};
use super::device::{DeviceOperator, DeviceSolution, DeviceVector};
use super::kernels::{ComparisonWords, SignedIntervalWords, SignedWords};
use super::model::{Contraction, Diagnostic, Scale, SolveBudget, SparseMatrix, TickEstimate};
use super::request::AnalysisRequest;
use super::systems::ComparisonTiles;
use super::systems::{ComparisonTilesLaunch, compare_values};
use anyhow::{Context, Result};
use bad_econ_compute::Device;
use bad_econ_compute::system::{FIELD, ITEM, WORD};
use bad_econ_core::system::dispatch;
use serde::{Deserialize, Serialize};

struct DeviceResearch {
    inputs: DeviceOperator,
    input_values: DeviceOperator,
    hours: DeviceOperator,
    hour_values: DeviceOperator,
}

pub(super) struct DeviceAccounts {
    goods: DeviceOperator,
    goods_values: DeviceOperator,
    labor: DeviceOperator,
    labor_values: DeviceOperator,
    coupled: Option<DeviceOperator>,
    research: Option<DeviceResearch>,
}

pub(super) struct PlanAccount {
    pub(super) gross_requirements: DeviceSolution,
    pub(super) occupational_hours: Diagnostic<DeviceVector>,
}

impl DeviceAccounts {
    pub(super) fn upload(device: &Device, request: &AnalysisRequest) -> Result<Self> {
        let goods = &request.goods;
        let labor = &request.labor;
        (goods.rows() == goods.columns() && goods.rows() == labor.columns() && labor.rows() > 0)
            .then_some(())
            .context("goods and occupational account dimensions disagree")?;
        let research = request
            .research
            .as_ref()
            .map(|research| {
                (research.inputs.rows() == goods.rows()
                    && research.hours.rows() == labor.rows()
                    && research.inputs.columns() == research.hours.columns())
                .then(|| DeviceResearch {
                    inputs: DeviceOperator::new(device, &research.inputs),
                    input_values: DeviceOperator::new(device, &research.inputs.transpose()),
                    hours: DeviceOperator::new(device, &research.hours),
                    hour_values: DeviceOperator::new(device, &research.hours.transpose()),
                })
                .context("research input and occupational-hour dimensions disagree")
            })
            .transpose()?;
        let coupled = request
            .reproduction
            .as_ref()
            .map(|reproduction| {
                SparseMatrix::coupled(goods, labor, &reproduction.goods, &reproduction.training)
                    .map(|coupled| DeviceOperator::new(device, &coupled))
            })
            .transpose()?;
        Ok(Self {
            goods: DeviceOperator::new(device, goods),
            goods_values: DeviceOperator::new(device, &goods.transpose()),
            labor: DeviceOperator::new(device, labor),
            labor_values: DeviceOperator::new(device, &labor.transpose()),
            coupled,
            research,
        })
    }

    pub(super) fn occupational_hours(
        &self,
        device: &Device,
        gross_requirements: &DeviceVector,
    ) -> Result<DeviceVector> {
        self.labor.apply(device, gross_requirements)
    }

    pub(super) fn external_values(
        &self,
        device: &Device,
        weights: &DeviceVector,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<DeviceSolution> {
        let forcing = self.labor_values.apply(device, weights)?;
        self.goods_values
            .solve(device, &forcing, certificate, budget)
    }

    pub(super) fn goods_requirements(
        &self,
        device: &Device,
        demand: &DeviceVector,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<DeviceSolution> {
        self.goods.solve(device, demand, certificate, budget)
    }

    pub(super) fn coupled_values(
        &self,
        device: &Device,
        scale: Scale,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<Diagnostic<DeviceSolution>> {
        match &self.coupled {
            None => Ok(Diagnostic::Inapplicable),
            Some(coupled) => {
                let rhs = std::iter::repeat_n(0, self.goods.rows)
                    .chain(std::iter::repeat_n(
                        u64::from(scale.get()),
                        coupled.rows - self.goods.rows,
                    ))
                    .collect::<Vec<_>>();
                let solution = coupled.solve(
                    device,
                    &DeviceVector::from_ticks(device, &rhs)?,
                    certificate,
                    budget,
                )?;
                let status = solution.values(device)?.map(|_| ());
                Ok(status.map(|()| solution))
            }
        }
    }

    pub(super) fn research_values(
        &self,
        device: &Device,
        goods_values: &DeviceVector,
        weights: &DeviceVector,
    ) -> Result<Diagnostic<DeviceVector>> {
        match &self.research {
            None => Ok(Diagnostic::Inapplicable),
            Some(research) => Ok(Diagnostic::Available(
                research
                    .input_values
                    .apply(device, goods_values)?
                    .add(device, &research.hour_values.apply(device, weights)?)?,
            )),
        }
    }

    pub(super) fn production_plan(
        &self,
        device: &Device,
        final_demand: &DeviceVector,
        attempts: Option<&DeviceVector>,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<PlanAccount> {
        let research = self.research.as_ref().zip(attempts);
        let demand = match research {
            Some((research, attempts)) => {
                final_demand.add(device, &research.inputs.apply(device, attempts)?)?
            }
            None => final_demand.clone(),
        };
        let gross_requirements = self.goods_requirements(device, &demand, certificate, budget)?;
        let occupational_hours = gross_requirements.values(device)?.try_map(|requirements| {
            let production = self.occupational_hours(device, requirements)?;
            match research {
                Some((research, attempts)) => {
                    production.add(device, &research.hours.apply(device, attempts)?)
                }
                None => Ok(production),
            }
        })?;
        Ok(PlanAccount {
            gross_requirements,
            occupational_hours,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparatorContext {
    pub population: String,
    pub classification: String,
    pub period: String,
    pub convention: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Sign {
    NonNegative,
    Negative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SignedTicks {
    pub sign: Sign,
    pub magnitude: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SignedEstimate {
    pub low: SignedTicks,
    pub high: SignedTicks,
}

impl From<SignedWords> for SignedTicks {
    fn from(words: SignedWords) -> Self {
        Self {
            sign: match words.sign {
                0 => Sign::NonNegative,
                _ => Sign::Negative,
            },
            magnitude: words.magnitude.into(),
        }
    }
}

impl From<SignedIntervalWords> for SignedEstimate {
    fn from(words: SignedIntervalWords) -> Self {
        Self {
            low: words.lower.into(),
            high: words.upper.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ComparatorReport {
    pub context: ComparatorContext,
    pub surplus: SignedEstimate,
    pub rate: Diagnostic<SignedEstimate>,
    pub rate_scale: u32,
}

pub(super) fn comparator(
    device: &Device,
    context: ComparatorContext,
    living: u64,
    requirement: &DeviceVector,
    scale: Scale,
) -> Result<ComparatorReport> {
    let labels = [
        &context.population,
        &context.classification,
        &context.period,
        &context.convention,
    ];
    (requirement.length == 1 && labels.iter().all(|label| !label.trim().is_empty()))
        .then_some(())
        .context("comparator requires complete context and a scalar requirement")?;
    let living = TickEstimate::admit(living)?;
    let output = device.empty(ComparisonWords::WORDS);
    let control = AnalyticControl::new(device, 1);
    dispatch::<_, ComparisonTiles>(
        device,
        compare_values,
        single().axis(FIELD, ComparisonWords::WORDS).axis(WORD, 1),
        |binder| ComparisonTilesLaunch {
            requirement: intervals(binder, &requirement.data, ITEM, 1),
            output: binder.bind(&output, &[ITEM, FIELD], &[1, ComparisonWords::WORDS]),
            status: control.status(binder),
            overflow: control.overflow(binder, 1),
            living_low: living as u32,
            living_high: (living >> 32) as u32,
            scale: scale.get(),
        },
    );
    let status = control.reported(device)?;
    let comparison = bytemuck::pod_read_unaligned::<ComparisonWords>(bytemuck::cast_slice(
        &device.read(&output)?,
    ));
    Ok(ComparatorReport {
        context,
        surplus: comparison.surplus.into(),
        rate: status.diagnostic(comparison.rate.into()),
        rate_scale: scale.get(),
    })
}
