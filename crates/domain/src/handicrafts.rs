use super::{Good, Scenario, Technique, industry::Recipe, inputs::InputTicks};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handicraft {
    Timber,
    Toolmaking,
}

impl Handicraft {
    pub const ALL: [Self; 2] = [Self::Timber, Self::Toolmaking];
    pub const DAYS_APART: u32 = 7;
    const MINUTES: u64 = 300;
    const TIMBER_PER_MILLE: u64 = 200;

    pub const fn good(self) -> Good {
        match self {
            Self::Timber => Good::Wood,
            Self::Toolmaking => Good::Tools,
        }
    }

    pub const fn material(self) -> Option<Good> {
        match self {
            Self::Timber => None,
            Self::Toolmaking => Some(Good::Wood),
        }
    }

    pub fn recipe(self, scenario: &Scenario) -> Recipe {
        let price = |good| u64::from(scenario.initial_price(good)).max(1);
        let wage = u64::from(scenario.config().wage).max(1);
        let output = (Self::MINUTES * wage / price(self.good())).max(1);
        let value = output * price(self.good());
        let timber = self.material().map_or(0, |material| {
            (value * Self::TIMBER_PER_MILLE).div_ceil(1000 * price(material))
        });
        let spent = timber * self.material().map_or(0, price);
        Recipe {
            technique: Technique {
                labor_minutes: value.saturating_sub(spent).div_ceil(wage).max(1) as u32,
                input_ticks: InputTicks::slots(timber as u32, 0),
                output_ticks: output as u32,
                crew: Technique::SINGLE,
            },
            inputs: [self.material(), None],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CohortSizes, Economy, Experiment};

    #[test]
    fn handicrafts_earn_a_labourers_wage_and_make_little() {
        [Economy::Agrarian, Economy::Industrial]
            .into_iter()
            .for_each(|economy| {
                let scenario = Scenario::for_people(
                    20_000,
                    CohortSizes::default(),
                    economy,
                    5,
                    Experiment::Baseline,
                )
                .unwrap();
                Handicraft::ALL.into_iter().for_each(|craft| {
                    let Recipe { technique, inputs } = craft.recipe(&scenario);
                    let price = |good| u64::from(scenario.initial_price(good));
                    let materials =
                        inputs[0].map_or(0, price) * u64::from(technique.input_ticks.first());
                    let wages =
                        u64::from(technique.labor_minutes) * u64::from(scenario.config().wage);
                    let value = u64::from(technique.output_ticks) * price(craft.good());
                    assert!((value..value + 20).contains(&(wages + materials)));
                    assert!(technique.labor_minutes <= 300);
                    let works = scenario.entry_technique(craft.good()).unwrap();
                    let daily = works.output_ticks * (600 / works.labor_minutes);
                    assert!(technique.output_ticks * 5 <= daily);
                });
            });
    }
}
