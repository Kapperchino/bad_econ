use crate::domain::{
    Actor, Field, StateColumn,
    company::{BusinessLine, CompanySize},
    enterprise::EnterpriseState,
};
use crate::simulation::{
    Simulation, decode, enterprise::acquisitions::CompanyFounders, gpu::device::WordRange,
    storage::layout::TICK_WORDS,
};
use anyhow::Result;
use std::{collections::BTreeMap, ops::Range};

pub(crate) struct CompanyReport {
    pub firms: Vec<Actor>,
    pub companies: Vec<Business>,
}

pub(crate) struct Business {
    pub identity: u64,
    pub open_site: u64,
    pub line: Option<BusinessLine>,
    pub size: CompanySize,
    pub profit: i128,
}

impl Simulation {
    fn column_words(&self, column: impl Into<StateColumn>, rows: Range<usize>) -> WordRange<'_> {
        WordRange {
            tensor: &self.economy.state,
            start: (column.into().index() * self.economy.config.state_stride as usize + rows.start)
                * TICK_WORDS,
            words: rows.len() * TICK_WORDS,
        }
    }

    pub(crate) fn company_report(&mut self) -> Result<CompanyReport> {
        let actors = &self.metadata.actors;
        let start = actors.firm_indices().next().unwrap_or(actors.len());
        let read = |field: Field| -> Result<Vec<u64>> {
            let range = self.column_words(field, start..actors.len());
            Ok(decode(&self.device.read_range(
                range.tensor,
                range.start,
                range.words,
            )?))
        };
        let statuses = read(Field::EnterpriseStatus)?;
        let models = read(Field::EnterpriseModel)?;
        let opening = read(Field::BusinessOpeningCash)?;
        let closing = read(Field::BusinessClosingCash)?;
        let founders = CompanyFounders::from(self.metadata.company_founders());
        let mut companies = BTreeMap::new();
        let mut firms = Vec::new();
        for index in actors.firm_indices() {
            let actor = actors.at(index);
            let id = founders.company(actor.identity);
            let row = index - start;
            let business = companies.entry(id).or_insert(Business {
                identity: id,
                open_site: actor.identity,
                line: None,
                size: CompanySize::default(),
                profit: 0,
            });
            business.profit += i128::from(closing[row]) - i128::from(opening[row]);
            if statuses[row] != u64::from(EnterpriseState::Closed) {
                let line = BusinessLine::from_site(actor.kind, models[row])?;
                business.line = match business.size.sites {
                    0 => Some(line),
                    _ => business.line.filter(|&previous| previous == line),
                };
                if business.size.sites == 0 || actor.identity == id {
                    business.open_site = actor.identity;
                }
                business.size.count_site(actor.capacity);
                firms.push(actor);
            }
        }
        Ok(CompanyReport {
            firms,
            companies: companies
                .into_values()
                .filter(|company| company.size.sites > 0)
                .collect(),
        })
    }
}
