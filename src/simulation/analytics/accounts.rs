use super::kernels::{ComparisonWords, SignedIntervalWords, SignedWords};
use super::*;
use crate::simulation::system::LaunchShape;

pub struct AccountModel {
    goods: SparseMatrix,
    labor: SparseMatrix,
    reproduction: Option<ReproductionModel>,
    research: Option<ResearchModel>,
}

pub struct ReproductionModel {
    coupled: SparseMatrix,
}

pub struct ResearchModel {
    inputs: SparseMatrix,
    hours: SparseMatrix,
}

impl AccountModel {
    pub fn new(goods: SparseMatrix, labor: SparseMatrix) -> Result<Self> {
        match goods.rows == goods.columns && goods.rows == labor.columns && labor.rows > 0 {
            true => Ok(Self {
                goods,
                labor,
                reproduction: None,
                research: None,
            }),
            false => Err(anyhow!(
                "goods and occupational account dimensions disagree"
            )),
        }
    }

    pub fn with_reproduction(
        mut self,
        goods: SparseMatrix,
        training: SparseMatrix,
    ) -> Result<Self> {
        self.reproduction = Some(ReproductionModel {
            coupled: SparseMatrix::coupled(&self.goods, &self.labor, &goods, &training)?,
        });
        Ok(self)
    }

    pub fn with_research(mut self, inputs: SparseMatrix, hours: SparseMatrix) -> Result<Self> {
        match inputs.rows == self.goods.rows
            && hours.rows == self.labor.rows
            && inputs.columns == hours.columns
        {
            true => {
                self.research = Some(ResearchModel { inputs, hours });
                Ok(self)
            }
            false => Err(anyhow!(
                "research input and occupational-hour dimensions disagree"
            )),
        }
    }

    pub fn upload(&self, device: &Device) -> Result<DeviceAccounts> {
        let coupled = self
            .reproduction
            .as_ref()
            .map(|reproduction| DeviceOperator::new(device, &reproduction.coupled));
        let research = self.research.as_ref().map(|research| DeviceResearch {
            inputs: DeviceOperator::new(device, &research.inputs),
            input_values: DeviceOperator::new(device, &research.inputs.transpose()),
            hours: DeviceOperator::new(device, &research.hours),
            hour_values: DeviceOperator::new(device, &research.hours.transpose()),
        });
        Ok(DeviceAccounts {
            goods: DeviceOperator::new(device, &self.goods),
            goods_values: DeviceOperator::new(device, &self.goods.transpose()),
            labor: DeviceOperator::new(device, &self.labor),
            labor_values: DeviceOperator::new(device, &self.labor.transpose()),
            coupled,
            research,
        })
    }
}

struct DeviceResearch {
    inputs: DeviceOperator,
    input_values: DeviceOperator,
    hours: DeviceOperator,
    hour_values: DeviceOperator,
}

pub struct DeviceAccounts {
    goods: DeviceOperator,
    goods_values: DeviceOperator,
    labor: DeviceOperator,
    labor_values: DeviceOperator,
    coupled: Option<DeviceOperator>,
    research: Option<DeviceResearch>,
}

pub struct PlanAccount {
    pub gross_requirements: DeviceSolution,
    pub occupational_hours: Diagnostic<DeviceVector>,
}

impl DeviceAccounts {
    pub fn occupational_hours(
        &self,
        device: &Device,
        gross_requirements: &DeviceVector,
    ) -> Result<DeviceVector> {
        self.labor.apply(device, gross_requirements)
    }

    pub fn external_values(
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

    pub fn goods_requirements(
        &self,
        device: &Device,
        demand: &DeviceVector,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<DeviceSolution> {
        self.goods.solve(device, demand, certificate, budget)
    }

    pub fn coupled_values(
        &self,
        device: &Device,
        scale: u32,
        certificate: &Contraction,
        budget: SolveBudget,
    ) -> Result<Diagnostic<DeviceSolution>> {
        match &self.coupled {
            None => Ok(Diagnostic::Inapplicable),
            Some(coupled) => {
                let scale = Scale::try_from(scale)?;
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
                Ok(match solution.values(device)? {
                    Diagnostic::Available(_) => Diagnostic::Available(solution),
                    Diagnostic::Inadmissible => Diagnostic::Inadmissible,
                    _ => Diagnostic::UnresolvedAccuracy,
                })
            }
        }
    }

    pub fn research_values(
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
pub struct SignedInterval {
    pub lower: SignedTicks,
    pub upper: SignedTicks,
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

impl From<SignedIntervalWords> for SignedInterval {
    fn from(words: SignedIntervalWords) -> Self {
        Self {
            lower: words.lower.into(),
            upper: words.upper.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ComparatorReport {
    pub context: ComparatorContext,
    pub surplus: SignedInterval,
    pub rate: Diagnostic<SignedInterval>,
    pub rate_scale: u32,
}

pub fn comparator(
    device: &Device,
    context: ComparatorContext,
    living: u64,
    requirement: &DeviceVector,
    scale: u32,
) -> Result<ComparatorReport> {
    let labels = [
        &context.population,
        &context.classification,
        &context.period,
        &context.convention,
    ];
    let scale = Scale::try_from(scale)?;
    match requirement.length == 1 && labels.iter().all(|label| !label.trim().is_empty()) {
        false => Err(anyhow!(
            "comparator requires complete context and a scalar requirement"
        )),
        true => {
            let living = TickEstimate::admit(living)?;
            let output = device.empty(ComparisonWords::WORDS);
            let control = ControlBuffer::new(device);
            ValueComparison::launch(
                device,
                LaunchShape::groups(device, 1),
                ValueComparisonInputLaunch {
                    requirement: requirement.data.buffer_arg(),
                    output: output.buffer_arg(),
                    control: control.tensor().buffer_arg(),
                    living_low: living as u32,
                    living_high: (living >> 32) as u32,
                    scale: scale.get(),
                },
            );
            let status = AnalyticStatus::reported(status(device, &control)?);
            let comparison = bytemuck::pod_read_unaligned::<ComparisonWords>(bytemuck::cast_slice(
                &device.read(&output)?,
            ));
            Ok(ComparatorReport {
                context,
                surplus: comparison.surplus.into(),
                rate: status.flagged(comparison.rate.into()),
                rate_scale: scale.get(),
            })
        }
    }
}
