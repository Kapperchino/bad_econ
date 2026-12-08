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

impl FirmSite {
    pub(crate) fn read_all(simulation: &Simulation) -> Result<Vec<Self>> {
        let actors = &simulation.metadata.actors;
        let start = actors.firm_indices().next().unwrap_or(actors.len());
        let read = |field: Field| -> Result<Vec<u64>> {
            let range = column_words(simulation, field, start..actors.len());
            Ok(decode(&simulation.device.read_range(
                range.tensor,
                range.start,
                range.words,
            )?))
        };
        let statuses = read(Field::EnterpriseStatus)?;
        let models = read(Field::EnterpriseModel)?;
        let opening = read(Field::BusinessOpeningCash)?;
        let closing = read(Field::BusinessClosingCash)?;
        let founders = CompanyFounders::from(simulation.metadata.company_founders());
        actors
            .firm_indices()
            .map(|index| {
                let actor = actors.at(index);
                let row = index - start;
                Ok(Self {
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

fn column_words(
    simulation: &Simulation,
    column: impl Into<ColumnIndex>,
    rows: Range<usize>,
) -> WordRange<'_> {
    WordRange {
        tensor: &simulation.economy.state,
        start: (column.into().get() * simulation.economy.config.state_stride as usize + rows.start)
            * TICK_WORDS,
        words: rows.len() * TICK_WORDS,
    }
}
