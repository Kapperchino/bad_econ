use crate::runtime::ProfileChannel;
use crate::{
    domain::{
        ActorKind, Field, Good, RetailAccount, StateColumn,
        enterprise::{EnterpriseModel, EnterpriseState},
    },
    simulation::{Simulation, decode},
};
use anyhow::{Result, anyhow};
use std::fmt::Display;

const ROLES: [EnterpriseModel; 3] = EnterpriseModel::ALL;
const STATES: usize = EnterpriseState::ALL.len();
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

impl Simulation {
    pub(in crate::simulation) fn report_staple_supply(&mut self) -> Result<()> {
        if self.profiling(ProfileChannel::StapleSupply) {
            let count = self.metadata.actors.len();
            let first_firm = self.economy.config.first_firm as usize;
            let all = |field: Field| self.column_words(field, 0..count);
            let firms = |column: StateColumn| self.column_words(column, first_firm..count);
            let quote = |good: Good| StateColumn::Retail {
                account: RetailAccount::Quote,
                good,
                fields: self.economy.config.fields as usize,
            };
            let columns = self
                .device
                .read_ranges([
                    all(Field::Cash),
                    all(Field::Grain),
                    all(Field::Flour),
                    all(Field::Bread),
                    all(Field::LivingMembers),
                    all(Field::LandPlots),
                    firms(Field::EnterpriseModel.into()),
                    firms(Field::EnterpriseStatus.into()),
                    firms(Field::Price.into()),
                    firms(quote(Good::Flour)),
                    firms(quote(Good::Bread)),
                ])?
                .map(|words| decode(&words));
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
                    ActorKind::Household => {
                        let members = members[row];
                        let group = HouseholdStockGroup::new(members, plots[row]);
                        let supply = &mut households[group as usize];
                        supply.people += u128::from(members);
                        supply
                    }
                    ActorKind::Firm(output) => {
                        let kind = u32::from(output);
                        let firm = row - first_firm;
                        let model = models[firm] as usize;
                        let state = EnterpriseState::try_from(states[firm])?;
                        let primary = match kind as usize {
                            good if good < PRIMARY_GOODS.len() => good,
                            _ => 0,
                        };
                        let supply = &mut businesses
                            .get_mut(model)
                            .ok_or_else(|| anyhow!("unknown enterprise model {model}"))?
                            [state as usize][primary];
                        let posted = prices[firm];
                        let quote_for = |good: Good, secondary: &[u64]| match kind {
                            primary if primary == u32::from(good) => posted,
                            _ if model != EnterpriseModel::Producer as usize => secondary[firm],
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
                supply.cash += u128::from(cash[row]);
                supply.grain += u128::from(grain[row]);
                supply.flour += u128::from(flour[row]);
                supply.bread += u128::from(bread[row]);
            }
            let day = self.clock.day + 1;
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
