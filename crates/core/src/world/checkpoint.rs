use super::{Growth, TableStore, World};
use crate::{system::Moment, table::Mirror};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableRecord {
    pub rows: usize,
    pub columns: BTreeMap<String, Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub schema: String,
    pub seed: u64,
    pub day: u32,
    pub tables: BTreeMap<String, TableRecord>,
    #[serde(default)]
    pub identities: BTreeMap<String, u64>,
}

fn hexadecimal(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

impl World {
    fn recorded(&self) -> impl Iterator<Item = &TableStore> {
        let seating = self.tables.seating();
        self.kept()
            .filter(move |table| !seating.contains(table.schema.name))
    }

    fn schema_hash(&self) -> String {
        let mut columns = self
            .recorded()
            .flat_map(|table| &table.schema.columns)
            .map(|column| {
                let [outer, inner] = column.extents.map(|key| self.extents.count(key));
                format!(
                    "{}::{}:{}x{outer}x{inner}",
                    column.id.table, column.id.name, column.words
                )
            })
            .collect::<Vec<_>>();
        columns.sort_unstable();
        hexadecimal(&Sha256::digest(columns.join("\n")))
    }

    pub fn checkpoint(&self) -> Result<Checkpoint> {
        Ok(Checkpoint {
            schema: self.schema_hash(),
            seed: self.moment.seed,
            day: self.moment.day,
            identities: self
                .identities
                .iter()
                .map(|(name, next)| (name.to_string(), *next))
                .collect(),
            tables: self
                .recorded()
                .map(|table| {
                    let mirror = self.mirrored(table.schema.name)?;
                    let columns = mirror
                        .layout
                        .spans()
                        .iter()
                        .map(|span| {
                            let cells = table.rows * span.words as usize;
                            let words = span
                                .starts(table.stride)
                                .flat_map(|start| &mirror.words[start..start + cells])
                                .copied()
                                .collect();
                            (span.column.name.to_string(), words)
                        })
                        .collect();
                    Ok((
                        table.schema.name.to_string(),
                        TableRecord {
                            rows: table.rows,
                            columns,
                        },
                    ))
                })
                .collect::<Result<_>>()?,
        })
    }

    pub fn digest(&self) -> Result<String> {
        let checkpoint = self.checkpoint()?;
        let mut hash = Sha256::new();
        checkpoint.tables.iter().for_each(|(name, table)| {
            hash.update(name);
            hash.update(table.rows.to_le_bytes());
            table.columns.iter().for_each(|(column, words)| {
                hash.update(column);
                words
                    .iter()
                    .for_each(|word| hash.update(word.to_le_bytes()));
            });
        });
        Ok(hexadecimal(&hash.finalize()))
    }

    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        (checkpoint.schema == self.schema_hash())
            .then_some(())
            .ok_or_else(|| {
                anyhow!("the checkpoint was written by a world with other tables or columns")
            })?;
        let names = self
            .recorded()
            .map(|table| table.schema.name)
            .collect::<Vec<_>>();
        names.iter().try_for_each(|&name| {
            let record = checkpoint
                .tables
                .get(name)
                .with_context(|| format!("the checkpoint has no table {name}"))?;
            let table = self.table(name);
            let layout = self.tables.logical(table);
            let capacity = Growth::named(name, record.rows).capacity(table);
            let mut mirror = Mirror::empty(layout.clone(), capacity, record.rows);
            layout.spans().iter().try_for_each(|span| {
                let words = record
                    .columns
                    .get(span.column.name)
                    .filter(|words| words.len() == record.rows * span.row_words() as usize)
                    .with_context(|| {
                        format!(
                            "the checkpoint column {name}::{} is damaged",
                            span.column.name
                        )
                    })?;
                let cells = record.rows * span.words as usize;
                span.starts(mirror.stride)
                    .enumerate()
                    .for_each(|(key, start)| {
                        mirror.words[start..start + cells]
                            .copy_from_slice(&words[key * cells..(key + 1) * cells]);
                    });
                Ok::<_, anyhow::Error>(())
            })?;
            self.upload_named(name, &mirror);
            Ok::<_, anyhow::Error>(())
        })?;
        self.identities = names
            .into_iter()
            .filter_map(|name| checkpoint.identities.get(name).map(|&next| (name, next)))
            .collect();
        self.moment = Moment {
            seed: checkpoint.seed,
            day: checkpoint.day,
            ..Moment::default()
        };
        self.clear_faults();
        self.open()
    }
}
