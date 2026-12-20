use super::device::{DeviceOperator, DeviceVector};
use super::model::{Contraction, Diagnostic, Scale, SolveBudget, SparseMatrix, TickEstimate};
use super::request::AnalysisRequest;
use super::solver::DeviceSolution;
use super::systems::{Comparing, Pivot, compare, judge_divisor};
use super::tables::*;
use anyhow::{Context, Result};
use bad_econ_compute::Device;
use bad_econ_core::{
    play::Play,
    world::{TableStore, World},
};
use serde::{Deserialize, Serialize};

struct DeviceResearch {
    inputs: DeviceOperator,
    input_values: DeviceOperator,
    hours: DeviceOperator,
    hour_values: DeviceOperator,
}

pub(super) struct DeviceAccounts {
    pub(super) goods: DeviceOperator,
    goods_values: DeviceOperator,
    pub(super) labor: DeviceOperator,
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
                let rhs = DeviceVector::from_ticks(device, &rhs)?;
                Ok(coupled
                    .solve(device, &rhs, certificate, budget)?
                    .available())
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
        let gross_requirements = self.goods.solve(device, &demand, certificate, budget)?;
        let occupational_hours = gross_requirements.values().try_map(|requirements| {
            let production = self.labor.apply(device, requirements)?;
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

impl From<f32> for SignedTicks {
    fn from(difference: f32) -> Self {
        Self {
            sign: match difference < 0.0 {
                true => Sign::Negative,
                false => Sign::NonNegative,
            },
            magnitude: difference.abs() as u64,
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
    let world = World::holding(
        device,
        [
            requirement.table::<Operand>(),
            TableStore::cleared::<Verdict>(device, 1),
            TableStore::cleared::<Comparison>(device, 1),
        ],
    );
    Play::new(&world)
        .tune(Pivot::new(0, scale))
        .tune(Comparing {
            living: TickEstimate::new(living)?.0,
            scale: scale.units(),
        })
        .run(judge_divisor)
        .run(compare);
    let status = AnalyticStatus::reported(&world)?;
    let comparison = world.read::<Comparison>()?;
    Ok(ComparatorReport {
        context,
        surplus: SignedEstimate {
            low: comparison.surplus_low(0).into(),
            high: comparison.surplus_high(0).into(),
        },
        rate: status.diagnostic(SignedEstimate {
            low: comparison.rate_low(0).into(),
            high: comparison.rate_high(0).into(),
        }),
        rate_scale: scale.get(),
    })
}
