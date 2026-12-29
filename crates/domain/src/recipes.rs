use super::{
    Good, ScenarioConfig, Technique, enterprise::EnterpriseModel, inputs::InputTicks, shifts::Trade,
};

const MARKUP_QUARTERS: u64 = 5;
const SHARE_SCALE: u64 = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchInputs {
    Amounts([u32; 2]),
    Shares([u32; 2]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildingRecipe {
    pub output: u32,
    pub inputs: BatchInputs,
}

const _: () = {
    let mut index = 0;
    while index < Good::COUNT {
        let good = Good::ALL[index];
        if let Some(recipe) = BuildingRecipe::of(good) {
            assert!(recipe.output > 0, "a batch must produce output");
            let inputs = good.inputs();
            let required = match recipe.inputs {
                BatchInputs::Amounts(amounts) => amounts,
                BatchInputs::Shares(shares) => {
                    let total = shares[0] as u64 + shares[1] as u64;
                    assert!(
                        MARKUP_QUARTERS * total < 4 * SHARE_SCALE,
                        "a batch must retain positive value"
                    );
                    shares
                }
            };
            let mut slot = 0;
            while slot < inputs.len() {
                assert!(
                    inputs[slot].is_some() == (required[slot] > 0),
                    "recipe and material slots disagree"
                );
                slot += 1;
            }
        }
        index += 1;
    }
};

impl BuildingRecipe {
    pub const fn of(good: Good) -> Option<Self> {
        match good {
            Good::Bread => Some(Self::amounts(1_280, [500, 0])),
            Good::Coal => Some(Self::amounts(9_700, [0, 0])),
            Good::Iron => Some(Self::amounts(39, [0, 0])),
            Good::Wood => Some(Self::amounts(2_550, [0, 0])),
            Good::Steel => Some(Self::shares(8, [200, 350])),
            Good::Tools => Some(Self::shares(23, [500, 50])),
            Good::Glass => Some(Self::shares(950, [150, 0])),
            Good::Linen => Some(Self::shares(160, [350, 0])),
            Good::Cloth => Some(Self::shares(7, [300, 30])),
            Good::Clothes => Some(Self::shares(5, [400, 100])),
            Good::LuxuryClothes => Some(Self::shares(5, [450, 30])),
            Good::Furniture => Some(Self::shares(60, [400, 30])),
            Good::LuxuryFurniture => Some(Self::shares(60, [450, 50])),
            Good::Locomotives => Some(Self::shares(1, [450, 50])),
            Good::Construction => Some(Self::shares(1, [170, 30])),
            Good::Grain
            | Good::Flour
            | Good::Flax
            | Good::Cotton
            | Good::Dye
            | Good::Housing
            | Good::Railway
            | Good::Fodder => None,
        }
    }

    pub fn materials(good: Good, output: u32, price: impl Fn(Good) -> u32) -> InputTicks {
        let value = u64::from(output) * u64::from(price(good));
        let shares = match Self::of(good).map(|recipe| recipe.inputs) {
            Some(BatchInputs::Shares(shares)) => shares,
            _ => [0; 2],
        };
        let [first, second] = good.inputs();
        let units = |input: Option<Good>, share: u32| {
            input.map_or(0, |input| {
                let price = SHARE_SCALE * u64::from(price(input).max(1));
                ((u64::from(share) * value + price / 2) / price) as u32
            })
        };
        InputTicks::slots(units(first, shares[0]), units(second, shares[1]))
    }

    const fn amounts(output: u32, inputs: [u32; 2]) -> Self {
        Self {
            output,
            inputs: BatchInputs::Amounts(inputs),
        }
    }

    const fn shares(output: u32, shares: [u32; 2]) -> Self {
        Self {
            output,
            inputs: BatchInputs::Shares(shares),
        }
    }

    pub fn technique(
        self,
        config: &ScenarioConfig,
        good: Good,
        trade: Trade,
        input_price: impl Fn(Good) -> u32,
    ) -> Technique {
        let crew = match good {
            Good::Construction => Technique::SINGLE,
            _ => EnterpriseModel::Producer.unit_crew(good),
        };
        let minutes = trade.minutes();
        let amounts = match self.inputs {
            BatchInputs::Amounts(amounts) => amounts,
            BatchInputs::Shares(shares) => {
                let total = u64::from(shares[0] + shares[1]);
                let batch_value = MARKUP_QUARTERS
                    * SHARE_SCALE
                    * u64::from(crew)
                    * u64::from(minutes)
                    * u64::from(config.wage);
                let retained = 4 * SHARE_SCALE - MARKUP_QUARTERS * total;
                let amount = |input: Option<Good>, share: u32| {
                    input.map_or(0, |input| {
                        let price = u64::from(input_price(input).max(1)) * retained;
                        ((u64::from(share) * batch_value + price * SHARE_SCALE / 2)
                            / (price * SHARE_SCALE)) as u32
                    })
                };
                let [first, second] = good.inputs();
                [amount(first, shares[0]), amount(second, shares[1])]
            }
        };
        Technique {
            labor_minutes: minutes,
            input_ticks: InputTicks::slots(amounts[0], amounts[1]),
            output_ticks: self.output,
            crew,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Economy, Experiment, GroupTarget, Scenario};

    #[test]
    fn building_recipes_spend_their_input_shares_at_opening_prices() {
        let scenario = Scenario::for_people(
            100_000,
            GroupTarget::usual(100_000),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )
        .unwrap();
        let config = scenario.config();
        Good::ALL
            .into_iter()
            .filter_map(|good| BuildingRecipe::of(good).map(|recipe| (good, recipe)))
            .for_each(|(good, recipe)| {
                let technique = crate::food::technique(config, good);
                let value = u64::from(crate::prices::production_price(config, good))
                    * u64::from(technique.output_ticks);
                let shares = match recipe.inputs {
                    BatchInputs::Shares(shares) => shares,
                    BatchInputs::Amounts(_) => [0; 2],
                };
                println!(
                    "{good:?}: crew {} output {} inputs {:?} {:?}",
                    technique.crew,
                    technique.output_ticks,
                    good.inputs(),
                    technique.input_ticks
                );
                good.inputs()
                    .into_iter()
                    .zip(technique.input_ticks.into_array())
                    .zip(shares)
                    .filter_map(|((input, ticks), share)| input.map(|input| (input, ticks, share)))
                    .filter(|&(_, ticks, share)| share > 0 && ticks > 0)
                    .for_each(|(input, ticks, share)| {
                        let spent = u64::from(ticks)
                            * u64::from(crate::prices::production_price(config, input))
                            * 1000
                            / value;
                        println!("  {input:?}: {spent} per mille against {share}");
                        assert!(
                            spent.abs_diff(u64::from(share)) * 10 <= u64::from(share),
                            "{good:?} spends {spent} per mille on {input:?}, not {share}"
                        );
                    });
            });
    }

    #[test]
    fn a_new_builder_earns_more_than_its_materials_and_wages_cost() {
        [Economy::Agrarian, Economy::Industrial]
            .into_iter()
            .for_each(|economy| {
                let scenario = Scenario::for_people(
                    20_000,
                    GroupTarget::usual(20_000),
                    economy,
                    42,
                    Experiment::Baseline,
                )
                .unwrap();
                let technique = scenario.entry_technique(Good::Construction).unwrap();
                let materials = Good::Construction
                    .inputs()
                    .into_iter()
                    .zip(technique.input_ticks.into_array())
                    .filter_map(|(input, units)| {
                        input.map(|input| scenario.initial_price(input) * units)
                    })
                    .sum::<u32>();
                let wages = technique.labor_minutes * technique.crew * scenario.config().wage;
                let revenue = technique.output_ticks * scenario.initial_price(Good::Construction);
                assert!(technique.input_ticks.first() > 0);
                assert!(revenue > materials + wages);
            });
    }
}
