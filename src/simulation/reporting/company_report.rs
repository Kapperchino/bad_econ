use crate::domain::{
    Actor, ColumnIndex, Field, Identity,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use crate::simulation::{
    Simulation,
    enterprise::acquisitions::CompanyFounders,
    gpu::device::WordRange,
    storage::layout::{TICK_WORDS, decode},
};
use anyhow::Result;
use std::ops::Range;

pub(crate) struct FirmSite {
    pub actor: Actor,
    pub company: Identity,
    pub state: EnterpriseState,
    pub model: EnterpriseModel,
    pub profit: i128,
}

impl Simulation {
    fn column_words(&self, column: impl Into<ColumnIndex>, rows: Range<usize>) -> WordRange<'_> {
        WordRange {
            tensor: &self.economy.state,
            start: (column.into().get() * self.economy.config.state_stride as usize + rows.start)
                * TICK_WORDS,
            words: rows.len() * TICK_WORDS,
        }
    }

    pub(crate) fn firm_sites(&mut self) -> Result<Vec<FirmSite>> {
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
        actors
            .firm_indices()
            .map(|index| {
                let actor = actors.at(index);
                let row = index - start;
                Ok(FirmSite {
                    company: founders.company(actor.identity),
                    state: EnterpriseState::try_from(statuses[row])?,
                    model: EnterpriseModel::try_from(models[row])?,
                    profit: i128::from(closing[row]) - i128::from(opening[row]),
                    actor,
                })
            })
            .collect()
    }
}
