use super::groups::{CASH_WORDS, HOUSEHOLD_BANDS, TRIAL_WORDS, TRIALS, Wealth};
use std::collections::BTreeMap;

const LAYER_WORDS: usize = 4;
const LAYERS: usize = (CASH_WORDS - 1) / LAYER_WORDS;
const _: () = assert!(HOUSEHOLD_BANDS == LAYERS + 1);
const ROOT_SCALE: f64 = 65_536.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Layer {
    members: u32,
    amount: u64,
    roots: u64,
    pub bread: u64,
    pub coal: u64,
    pub wood: u64,
    pub warmed: u32,
    pub income: u64,
    pub arrears: u64,
    pub working: u32,
    pub eaten: u32,
    pub trials: [Ordeal; TRIALS],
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
            ..Self::default()
        }
    }

    fn joined(self, other: Self) -> Self {
        Self {
            members: self.members + other.members,
            amount: self.amount + other.amount,
            roots: self.roots + other.roots,
            bread: self.bread + other.bread,
            coal: self.coal + other.coal,
            wood: self.wood + other.wood,
            warmed: self.warmed + other.warmed,
            income: self.income + other.income,
            arrears: self.arrears + other.arrears,
            working: self.working + other.working,
            eaten: self.eaten + other.eaten,
            trials: std::array::from_fn(|i| self.trials[i].joined(other.trials[i])),
        }
    }

    fn of_each(self, total: u64) -> u64 {
        total / u64::from(self.members.max(1))
    }

    fn height(self) -> u32 {
        u32::try_from(self.of_each(self.roots)).unwrap_or(u32::MAX)
    }

    fn distance(self, richer: Self) -> f64 {
        let level = |layer: Self| {
            let people = f64::from(layer.members.max(1));
            [
                (layer.amount as f64 / people).ln_1p(),
                f64::from(layer.working) / people,
                (layer.bread as f64 / people).ln_1p(),
                (layer.coal as f64 / people).ln_1p(),
                (layer.wood as f64 / people).ln_1p(),
                (layer.income as f64 / people).ln_1p(),
                (layer.arrears as f64 / people).ln_1p(),
                f64::from(layer.trials[0].people) / people,
                f64::from(layer.trials[1].people) / people,
            ]
        };
        let loss = level(self)
            .into_iter()
            .zip(level(richer))
            .map(|(left, right)| (left - right).powi(2))
            .sum::<f64>();
        let [poor, rich] = [self.members, richer.members].map(f64::from);
        loss * poor * rich / (poor + rich)
    }

    fn holdings(self) -> impl Iterator<Item = u32> {
        let amounts = [self.bread, self.income, self.arrears];
        [self.members, self.working]
            .into_iter()
            .chain(
                amounts
                    .into_iter()
                    .flat_map(|v| [v as u32, (v >> 32) as u32]),
            )
            .chain(self.trials.into_iter().flat_map(Ordeal::words))
            .chain(
                [self.coal, self.wood]
                    .into_iter()
                    .flat_map(|v| [v as u32, (v >> 32) as u32]),
            )
            .chain([self.warmed, self.eaten])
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
    broke: Layer,
    layers: Vec<Layer>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Ordeal {
    people: u32,
    days: u64,
    squares: u64,
}

impl Ordeal {
    const FINENESS: u32 = 4;

    pub fn experienced(people: u32, days: u64) -> Self {
        let fine = days >> Self::FINENESS;
        Self {
            people: people * u32::from(days > 0),
            days: days * u64::from(people),
            squares: fine * fine * u64::from(people),
        }
    }

    fn joined(self, other: Self) -> Self {
        Self {
            people: self.people + other.people,
            days: self.days + other.days,
            squares: self.squares + other.squares,
        }
    }

    fn words(self) -> [u32; TRIAL_WORDS] {
        let halves = |amount: u64| [amount as u32, (amount >> u32::BITS) as u32];
        let [[days, more_days], [squares, more_squares]] = [self.days, self.squares].map(halves);
        [self.people, days, more_days, squares, more_squares]
    }
}

impl Savings {
    pub fn required_bands(&self) -> usize {
        self.layers.len() + 1
    }

    pub fn of(people: impl IntoIterator<Item = Layer>) -> Self {
        let mut bands =
            people
                .into_iter()
                .fold(BTreeMap::<[u64; 9], Layer>::new(), |mut bands, person| {
                    let wealth = Wealth(
                        person
                            .of_each(person.amount)
                            .max(u64::from(person.amount > 0)),
                    );
                    let key = match person.amount {
                        0 => [0; 9],
                        _ => [
                            wealth.doublings(),
                            wealth.fine(),
                            u64::from(person.working > 0),
                            person.of_each(person.bread).min(14),
                            person.of_each(person.coal).min(14),
                            person.of_each(person.wood).min(14),
                            Wealth(person.of_each(person.income)).doublings(),
                            u64::from(person.arrears > 0),
                            u64::from(person.trials[0].people > 0)
                                + 2 * u64::from(person.trials[1].people > 0),
                        ],
                    };
                    let band = bands.entry(key).or_default();
                    *band = band.joined(person);
                    bands
                });
        let broke = bands.remove(&[0; 9]).unwrap_or_default();
        Self {
            broke,
            layers: condensed(bands.into_values().collect()),
        }
    }

    pub fn words(&self) -> impl Iterator<Item = u32> {
        let layer = |rank: usize| self.layers.get(rank).copied().unwrap_or_default();
        let layers = (0..LAYERS).flat_map(move |rank| layer(rank).words());
        let bands = std::iter::once(self.broke).chain((0..LAYERS).map(layer));
        std::iter::once(self.broke.members)
            .chain(layers)
            .chain(bands.flat_map(Layer::holdings))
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
        assert_eq!([words[5], words[9], words[13]], [60, 10, 5]);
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
