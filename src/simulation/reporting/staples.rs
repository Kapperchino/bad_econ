use crate::{
    domain::{
        Field, Good, RetailAccount,
        enterprise::{EnterpriseModel, EnterpriseState},
    },
    simulation::{
        Simulation,
        storage::layout::{HIGH_WORD, LOW_WORD, TICK_WORDS, WORD_BYTES},
    },
};
use anyhow::{Result, anyhow};
use std::fmt::Display;

const ROLES: [EnterpriseModel; 3] = [
    EnterpriseModel::Producer,
    EnterpriseModel::Distributor,
    EnterpriseModel::Store,
];
const STATES: usize = EnterpriseState::Closed as usize + 1;
const PRIMARY_GOODS: [&str; 4] = ["Other", "Grain", "Flour", "Bread"];

#[derive(Debug, Clone, Copy)]
enum HouseholdStockGroup {
    LivingLanded,
    LivingLandless,
    Empty,
}

impl HouseholdStockGroup {
    const ALL: [Self; 3] = [Self::LivingLanded, Self::LivingLandless, Self::Empty];

    fn new(members: u64, plots: u64) -> Self {
        match (members, plots) {
            (0, _) => Self::Empty,
            (_, 0) => Self::LivingLandless,
            _ => Self::LivingLanded,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Quotes {
    count: usize,
    ticks: u128,
}

impl Quotes {
    fn record(&mut self, quote: u64) {
        self.count += usize::from(quote > 0);
        self.ticks += u128::from(quote);
    }
}

#[derive(Clone, Copy, Default)]
struct StapleSupply {
    accounts: usize,
    people: u128,
    cash: u128,
    grain: u128,
    flour: u128,
    bread: u128,
    flour_quotes: Quotes,
    bread_quotes: Quotes,
}

impl StapleSupply {
    fn report(&self, day: u64, role: impl Display, state: impl Display, primary: &str) {
        eprintln!(
            "STAPLE_SUPPLY day={day} role={role} state={state} primary={primary} accounts={} people={} cash={} grain={} flour={} bread={} flour_quotes={} flour_quote_ticks={} bread_quotes={} bread_quote_ticks={}",
            self.accounts,
            self.people,
            self.cash,
            self.grain,
            self.flour,
            self.bread,
            self.flour_quotes.count,
            self.flour_quotes.ticks,
            self.bread_quotes.count,
            self.bread_quotes.ticks,
        );
    }
}

fn tick(words: &[u32], row: usize) -> u64 {
    let at = row * TICK_WORDS;
    u64::from(words[at + LOW_WORD]) | (u64::from(words[at + HIGH_WORD]) << u32::BITS)
}

impl Simulation {
    pub(in crate::simulation) fn report_staple_supply(&mut self) -> Result<()> {
        if self.market_profiling("BAD_ECON_PROFILE_STAPLE_SUPPLY") {
            let count = self.metadata.actors.len();
            let first_firm = self.config.first_firm as usize;
            let stride = self.config.state_stride as usize;
            let all = |field: Field| {
                (
                    &self.state,
                    field as usize * stride * TICK_WORDS,
                    count * TICK_WORDS,
                )
            };
            let firms = |field: usize| {
                (
                    &self.state,
                    (field * stride + first_firm) * TICK_WORDS,
                    (count - first_firm) * TICK_WORDS,
                )
            };
            let quote = |good: Good| {
                self.config.fields as usize - RetailAccount::FIELDS
                    + RetailAccount::Quote as usize * Good::COUNT
                    + good as usize
                    - 1
            };
            let columns = self.device.read_ranges([
                all(Field::Cash),
                all(Field::Grain),
                all(Field::Flour),
                all(Field::Bread),
                all(Field::LivingMembers),
                all(Field::LandPlots),
                firms(Field::EnterpriseModel as usize),
                firms(Field::EnterpriseStatus as usize),
                firms(Field::Price as usize),
                firms(quote(Good::Flour)),
                firms(quote(Good::Bread)),
            ])?;
            self.readback_bytes +=
                (columns.iter().map(Vec::len).sum::<usize>() * WORD_BYTES) as u64;
            let [
                cash,
                grain,
                flour,
                bread,
                members,
                plots,
                models,
                states,
                prices,
                flour_quotes,
                bread_quotes,
            ] = columns;
            let mut households = [StapleSupply::default(); HouseholdStockGroup::ALL.len()];
            let mut businesses =
                [[[StapleSupply::default(); PRIMARY_GOODS.len()]; STATES]; ROLES.len()];
            for (row, actor) in self.metadata.actors.iter().enumerate() {
                let supply = match actor.kind {
                    crate::domain::ActorKind::Household => {
                        let members = tick(&members, row);
                        let group = HouseholdStockGroup::new(members, tick(&plots, row));
                        let supply = &mut households[group as usize];
                        supply.people += u128::from(members);
                        supply
                    }
                    crate::domain::ActorKind::Firm(output) => {
                        let kind = u32::from(output);
                        let firm = row - first_firm;
                        let model = tick(&models, firm) as usize;
                        let state = EnterpriseState::try_from(tick(&states, firm))?;
                        let primary = match kind as usize {
                            good if good < PRIMARY_GOODS.len() => good,
                            _ => 0,
                        };
                        let supply = &mut businesses
                            .get_mut(model)
                            .ok_or_else(|| anyhow!("unknown enterprise model {model}"))?
                            [state as usize][primary];
                        let posted = tick(&prices, firm);
                        let quote_for = |good: Good, secondary: &[u32]| match kind {
                            primary if primary == good as u32 => posted,
                            _ if model != EnterpriseModel::Producer as usize => {
                                tick(secondary, firm)
                            }
                            _ => 0,
                        };
                        supply
                            .flour_quotes
                            .record(quote_for(Good::Flour, &flour_quotes));
                        supply
                            .bread_quotes
                            .record(quote_for(Good::Bread, &bread_quotes));
                        supply
                    }
                };
                supply.accounts += 1;
                supply.cash += u128::from(tick(&cash, row));
                supply.grain += u128::from(tick(&grain, row));
                supply.flour += u128::from(tick(&flour, row));
                supply.bread += u128::from(tick(&bread, row));
            }
            let day = self.day + 1;
            for (group, supply) in HouseholdStockGroup::ALL.into_iter().zip(households) {
                supply.report(day, "Household", format_args!("{group:?}"), "Other");
            }
            for (role, states) in ROLES.into_iter().zip(businesses) {
                for (state, groups) in states.into_iter().enumerate() {
                    let state = EnterpriseState::try_from(state as u64)?;
                    for (primary, supply) in PRIMARY_GOODS.into_iter().zip(groups) {
                        if supply.accounts > 0 {
                            supply.report(
                                day,
                                format_args!("{role:?}"),
                                format_args!("{state:?}"),
                                primary,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
