use super::World;
use crate::{system::Moment, table::TableSchema};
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
}

fn hexadecimal(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

fn schema_hash<'a>(
    schemas: impl Iterator<Item = &'a TableSchema>,
    count: impl Fn(crate::table::KeyCount) -> u32,
) -> String {
    let mut columns = schemas
        .flat_map(|schema| &schema.columns)
        .map(|column| {
            let [outer, inner] = column.extents.map(&count);
            format!(
                "{}::{}:{}x{outer}x{inner}",
                column.id.table, column.id.name, column.words
            )
        })
        .collect::<Vec<_>>();
    columns.sort_unstable();
    hexadecimal(&Sha256::digest(columns.join("\n")))
}

impl World {
    fn schema_hash(&self) -> String {
        schema_hash(
            self.tables.values().map(|table| table.schema.as_ref()),
            |key| self.extents.count(key),
        )
    }

    pub fn checkpoint(&self) -> Result<Checkpoint> {
        Ok(Checkpoint {
            schema: self.schema_hash(),
            seed: self.moment.seed,
            day: self.moment.day,
            tables: self
                .tables
                .iter()
                .map(|(name, table)| {
                    let mirror = table.download(&self.device)?;
                    let columns = table
                        .layout
                        .spans()
                        .iter()
                        .map(|span| {
                            let words = (0..span.outer as usize)
                                .flat_map(|outer| {
                                    (0..span.inner as usize).map(move |inner| [outer, inner])
                                })
                                .flat_map(|keys| {
                                    let start = span.word(table.stride, 0, keys);
                                    &mirror.words[start..start + table.rows * span.words as usize]
                                })
                                .copied()
                                .collect();
                            (span.column.name.to_string(), words)
                        })
                        .collect();
                    Ok((
                        name.to_string(),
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
        let names = self.tables.keys().copied().collect::<Vec<_>>();
        names.into_iter().try_for_each(|name| {
            let record = checkpoint
                .tables
                .get(name)
                .with_context(|| format!("the checkpoint has no table {name}"))?;
            let mut mirror = self.table(name).sized(&self.device, record.rows).mirror();
            mirror.rows = record.rows;
            let layout = mirror.layout.clone();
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
                (0..span.outer as usize)
                    .flat_map(|outer| (0..span.inner as usize).map(move |inner| [outer, inner]))
                    .enumerate()
                    .for_each(|(key, keys)| {
                        let start = span.word(mirror.stride, 0, keys);
                        mirror.words[start..start + cells]
                            .copy_from_slice(&words[key * cells..(key + 1) * cells]);
                    });
                Ok::<_, anyhow::Error>(())
            })?;
            self.upload_named(name, &mirror);
            Ok::<_, anyhow::Error>(())
        })?;
        self.moment = Moment {
            seed: checkpoint.seed,
            day: checkpoint.day,
            ..Moment::default()
        };
        self.device.clear(&self.faults);
        self.open()
    }
}
