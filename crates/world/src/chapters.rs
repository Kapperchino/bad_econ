use crate::tables::{Chapter, ChapterMirror, chapter};
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_core::{
    table::{ColumnMarker, Mirror, TableName},
    world::{TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::{Field, Scenario, State, labor::CHAPTER_WORDS};

#[derive(Clone, Copy)]
struct Record {
    members: u32,
    dispute: u32,
    days: u32,
    wage: u32,
    fear: u32,
    notoriety: u32,
}

impl Record {
    fn alone(state: &State, firm: usize) -> Self {
        let word = |field| state.get(field, firm) as u32;
        Self {
            members: word(Field::UnionMembers),
            dispute: word(Field::Dispute),
            days: word(Field::DisputeDays),
            wage: word(Field::AgreedWage),
            fear: word(Field::Intimidation),
            notoriety: word(Field::Notoriety),
        }
    }

    fn sharing(state: &State, firm: usize, place: usize) -> Self {
        let members = state.get(Field::UnionMembers, firm);
        let firms = u64::from(state.actors.at(firm).establishments.open.max(1));
        let place = place as u64;
        Self {
            members: (place < firms)
                .then(|| members / firms + u64::from(place < members % firms))
                .unwrap_or(0) as u32,
            dispute: 0,
            days: 0,
            wage: 0,
            fear: state.get(Field::Intimidation, firm) as u32,
            notoriety: state.get(Field::Notoriety, firm) as u32,
        }
    }

    fn opening(state: &State, firm: usize, place: usize) -> Self {
        match (state.actors.at(firm).establishments.open, place) {
            (0 | 1, 0) => Self::alone(state, firm),
            _ => Self::sharing(state, firm, place),
        }
    }

    fn saved(words: &[u32]) -> Self {
        Self {
            members: words[0],
            dispute: words[1],
            days: words[2],
            wage: words[3],
            fear: words[4],
            notoriety: words[5],
        }
    }

    fn words(self) -> [u32; CHAPTER_WORDS] {
        [
            self.members,
            self.dispute,
            self.days,
            self.wage,
            self.fear,
            self.notoriety,
        ]
    }
}

pub(crate) fn opening(
    device: &Device,
    scenario: &Scenario,
    state: &State,
    saved: &[u32],
) -> Option<TableStore> {
    let config = scenario.config();
    let first = scenario.population_rows();
    let chapters = config.chapters() as usize;
    config.labor.map(|_| {
        let rows = (state.actors.len() - first) * chapters;
        TableStore::written::<Chapter, ChapterMirror>(device, rows, |table| {
            (0..rows).for_each(|row| {
                let record = match saved.is_empty() {
                    true => Record::opening(state, first + row / chapters, row % chapters),
                    false => Record::saved(&saved[row * CHAPTER_WORDS..][..CHAPTER_WORDS]),
                };
                table.set_members(row, record.members);
                table.set_dispute(row, record.dispute);
                table.set_days(row, record.days);
                table.set_wage(row, record.wage);
                table.set_fear(row, record.fear);
                table.set_notoriety(row, record.notoriety);
            });
        })
    })
}

pub fn history(core: &CoreWorld, scenario: &Scenario, version: Version) -> Result<Vec<u32>> {
    match (scenario.config().chapters(), core.tables.get(Chapter::NAME)) {
        (2.., Some(_)) => {
            let columns = [
                chapter::members::ID,
                chapter::dispute::ID,
                chapter::days::ID,
                chapter::wage::ID,
                chapter::fear::ID,
                chapter::notoriety::ID,
            ];
            let mut read = core.read_columns(version, &columns)?;
            let mirror = Mirror::from(read.table::<Chapter>());
            let rows = mirror.rows;
            let table = ChapterMirror::from(mirror);
            Ok((0..rows)
                .flat_map(|row| {
                    Record {
                        members: table.members(row),
                        dispute: table.dispute(row),
                        days: table.days(row),
                        wage: table.wage(row),
                        fear: table.fear(row),
                        notoriety: table.notoriety(row),
                    }
                    .words()
                })
                .collect())
        }
        _ => Ok(Vec::new()),
    }
}
