use super::groups::{CASH_WORDS, TRIAL_WORDS, TRIALS, Wealth};
use std::collections::BTreeMap;

const LAYER_WORDS: usize = 4;
const LAYERS: usize = (CASH_WORDS - 1) / LAYER_WORDS;
const ROOT_SCALE: f64 = 65_536.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Layer {
    members: u32,
    amount: u64,
    roots: u64,
}

impl Layer {
    pub fn alike(members: u32, cash: u64) -> Self {
        Self::holding(members, cash * u64::from(members))
    }

    pub fn holding(members: u32, amount: u64) -> Self {
        let cash = amount / u64::from(members.max(1));
        let root = (cash as f64).sqrt() * ROOT_SCALE;
        Self {
            members,
            amount,
            roots: root as u64 * u64::from(members),
        }
    }

    fn joined(self, other: Self) -> Self {
        Self {
            members: self.members + other.members,
            amount: self.amount + other.amount,
            roots: self.roots + other.roots,
        }
    }

    fn of_each(self, total: u64) -> u64 {
        total / u64::from(self.members.max(1))
    }

    fn height(self) -> u32 {
        u32::try_from(self.of_each(self.roots)).unwrap_or(u32::MAX)
    }

    fn distance(self, richer: Self) -> f64 {
        let apart = f64::from(richer.height().abs_diff(self.height()));
        let [poor, rich] = [self.members, richer.members].map(f64::from);
        apart * apart * poor * rich / (poor + rich)
    }

    fn words(self) -> [u32; LAYER_WORDS] {
        [
            self.members,
            self.amount as u32,
            (self.amount >> u32::BITS) as u32,
            self.height(),
        ]
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Savings {
    broke: u32,
    layers: Vec<Layer>,
    trials: [Ordeal; TRIALS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Ordeal {
    people: u32,
    days: u64,
    squares: u64,
}

impl Ordeal {
    const FINENESS: u32 = 4;

    pub fn of(people: impl IntoIterator<Item = (u32, u64)>) -> Self {
        people.into_iter().filter(|&(_, days)| days > 0).fold(
            Self::default(),
            |all, (people, days)| {
                let fine = days >> Self::FINENESS;
                Self {
                    people: all.people + people,
                    days: all.days + days * u64::from(people),
                    squares: all.squares + fine * fine * u64::from(people),
                }
            },
        )
    }

    fn words(self) -> [u32; TRIAL_WORDS] {
        let halves = |amount: u64| [amount as u32, (amount >> u32::BITS) as u32];
        let [[days, more_days], [squares, more_squares]] = [self.days, self.squares].map(halves);
        [self.people, days, more_days, squares, more_squares]
    }
}

impl Savings {
    pub fn of(people: impl IntoIterator<Item = Layer>) -> Self {
        let mut bands =
            people
                .into_iter()
                .fold(BTreeMap::<[u64; 2], Layer>::new(), |mut bands, person| {
                    let wealth = Wealth(person.of_each(person.amount));
                    let band = bands
                        .entry([wealth.doublings(), wealth.fine()])
                        .or_default();
                    *band = band.joined(person);
                    bands
                });
        let broke = bands.remove(&[0, 0]).unwrap_or_default().members;
        Self {
            broke,
            layers: condensed(bands.into_values().collect()),
            ..Self::default()
        }
    }

    pub fn enduring(self, trials: [Ordeal; TRIALS]) -> Self {
        Self { trials, ..self }
    }

    pub fn words(&self) -> impl Iterator<Item = u32> {
        let layer = |rank: usize| self.layers.get(rank).copied().unwrap_or_default();
        let layers = (0..LAYERS).flat_map(move |rank| layer(rank).words());
        std::iter::once(self.broke)
            .chain(layers)
            .chain(self.trials.into_iter().flat_map(Ordeal::words))
    }
}

fn condensed(layers: Vec<Layer>) -> Vec<Layer> {
    let distance = |slot: usize| layers[slot].distance(layers[slot + 1]);
    let closest = (LAYERS..layers.len()).next().and_then(|_| {
        (1..layers.len())
            .map(|richer| richer - 1)
            .min_by(|&one, &other| distance(one).total_cmp(&distance(other)))
    });
    match closest {
        None => layers,
        Some(slot) => condensed(
            layers[..slot]
                .iter()
                .copied()
                .chain([layers[slot].joined(layers[slot + 1])])
                .chain(layers[slot + 2..].iter().copied())
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Detail, Economy, Experiment, Field, GroupTarget, PURSE_WORDS, Scenario};
    use anyhow::Result;

    #[test]
    fn a_group_remembers_who_is_poor() {
        let savings = Savings::of([
            Layer::alike(5, 0),
            Layer::alike(60, 20_000),
            Layer::alike(20, 500),
            Layer::alike(10, 40_000),
            Layer::alike(5, 90_000),
        ]);
        let words = savings.words().collect::<Vec<_>>();
        assert_eq!(words.len(), PURSE_WORDS);
        assert_eq!(words[..3], [5, 20, 10_000]);
        assert_eq!([words[5], words[9]], [70, 5]);
    }

    #[test]
    fn opening_wallets_hold_everybody_and_all_their_cash() -> Result<()> {
        let detail = Detail::from(GroupTarget::at_least_one(50));
        let scenario = Scenario::for_people(
            20_000,
            detail,
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let state = scenario.initial()?;
        assert_eq!(state.purses.len(), state.actors.len() * PURSE_WORDS);
        (0..scenario.population_rows()).for_each(|row| {
            let words = &state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            let layers = || words[1..CASH_WORDS].chunks_exact(LAYER_WORDS);
            let people = words[0] + layers().map(|layer| layer[0]).sum::<u32>();
            let cash = layers()
                .map(|layer| u64::from(layer[1]) | u64::from(layer[2]) << u32::BITS)
                .sum::<u64>();
            assert_eq!(u64::from(people), state.get(Field::LivingMembers, row));
            assert_eq!(cash, state.get(Field::Cash, row));
        });
        Ok(())
    }
}
