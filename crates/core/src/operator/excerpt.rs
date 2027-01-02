use super::arrange::RowCopy;
use crate::{
    Ticks,
    stream::starts,
    table::{Column, ColumnId, KeySet, Storage, TableLayout},
    world::{Partition, TableShape, TableStore},
};
use anyhow::Result;
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{
    Device,
    parallel::{
        columns::{Places, WordPatch},
        sparse::{AwaitedTicks, SparseTicks},
    },
};

const EXCERPT: &str = "excerpt";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickPatch {
    pub column: ColumnId,
    pub key: u32,
    pub row: u32,
    pub value: u64,
}

impl TickPatch {
    pub(crate) fn halves(&self) -> [u32; 2] {
        [self.value as u32, (self.value >> u32::BITS) as u32]
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ColumnPatches<'a> {
    pub column: ColumnId,
    pub patches: &'a [TickPatch],
}

impl<'a> ColumnPatches<'a> {
    pub fn grouped(patches: &'a [TickPatch]) -> impl Iterator<Item = Self> {
        patches
            .chunk_by(|before, after| before.column == after.column)
            .map(|patches| Self {
                column: patches[0].column,
                patches,
            })
    }

    pub fn lying_together(self, kept: KeySet) -> impl Iterator<Item = Self> {
        self.patches
            .chunk_by(move |before, after| kept.holds(before.key) == kept.holds(after.key))
            .map(move |patches| Self { patches, ..self })
    }

    pub fn outgrow(&self, table: &TableStore) -> bool {
        let span = table.layout.span(self.column);
        let mut patches = self.patches.iter();
        patches.any(|patch| span.outgrown(&patch.halves()))
    }

    pub fn words(self, table: &TableStore) -> impl Iterator<Item = WordPatch> + use<'a> {
        let ColumnId { table: owner, name } = self.column;
        assert!(
            !self.outgrow(table),
            "{owner}::{name} has no room for the values written to it"
        );
        let span = table.layout.span(self.column);
        let (base, stride) = (table.base, table.stride);
        self.patches.iter().flat_map(move |patch| {
            let at = base + span.word(stride, patch.row as usize, [0, patch.key as usize]);
            patch
                .halves()
                .into_iter()
                .take(span.words as usize)
                .zip(at as u32..)
                .map(|(value, at)| WordPatch { at, value })
        })
    }
}

enum Source {
    Table(TableStore),
    Part(Partition),
}

impl Source {
    fn cells(&self) -> &TableStore {
        match self {
            Self::Table(table) => table,
            Self::Part(partition) => &partition.cells,
        }
    }

    fn places(&self, device: &Device, rows: &[u32]) -> GpuBuffer {
        match self {
            Self::Table(_) => device.tensor(rows),
            Self::Part(partition) => partition.found(device, rows),
        }
    }

    fn lists(&self, column: ColumnId) -> bool {
        self.cells().layout.lists(column)
    }
}

#[derive(Clone, Copy)]
struct Strip {
    column: ColumnId,
    key: u32,
}

pub struct Excerpt {
    sources: Vec<Source>,
    rows: Vec<u32>,
    shape: TableShape,
    strips: Vec<Strip>,
}

impl Excerpt {
    pub fn new(table: &TableStore, rows: Vec<u32>, listed: impl Fn(ColumnId) -> bool) -> Self {
        Self::joined(table, [], rows, table.layout.retain(listed))
    }

    pub(crate) fn joined(
        table: &TableStore,
        parts: impl IntoIterator<Item = Partition>,
        rows: Vec<u32>,
        columns: TableLayout,
    ) -> Self {
        let sources = [Source::Table(table.clone())]
            .into_iter()
            .chain(parts.into_iter().map(Source::Part))
            .filter(|source| columns.spans().iter().any(|span| source.lists(span.column)))
            .collect::<Vec<_>>();
        let strips = columns
            .strips()
            .map(|(span, key)| {
                let ColumnId { table, name } = span.column;
                assert!(
                    span.value_words() as usize == <Ticks as Column>::WORDS,
                    "{table}::{name} holds no amount"
                );
                Strip {
                    column: span.column,
                    key,
                }
            })
            .collect();
        Self {
            strips,
            shape: TableShape {
                schema: table.schema.clone(),
                layout: columns.whole().packed(),
            },
            rows,
            sources,
        }
    }

    pub fn ticks(&self) -> usize {
        self.rows.len() * self.strips.len()
    }

    fn words(&self) -> usize {
        self.ticks() * <Ticks as Column>::WORDS
    }

    fn gather(&self, device: &Device, target: TableStore) {
        self.sources.iter().for_each(|source| {
            RowCopy {
                source: source.cells(),
                target: &target,
                rows: self.rows.len(),
                places: Places::From(&source.places(device, &self.rows)),
            }
            .run(device);
        });
    }

    pub fn read<'a>(
        device: &Device,
        excerpts: impl IntoIterator<Item = &'a Self> + Clone,
    ) -> Result<SparseTicks> {
        Self::request(device, excerpts).read(device)
    }

    pub fn request<'a>(
        device: &Device,
        excerpts: impl IntoIterator<Item = &'a Self> + Clone,
    ) -> AwaitedTicks {
        let held = || {
            let excerpts = excerpts.clone().into_iter();
            excerpts.filter(|excerpt| excerpt.ticks() > 0)
        };
        match held().map(Self::words).sum() {
            0 => AwaitedTicks::nothing(),
            words => {
                let buffer = device.empty(words);
                held().fold(0, |base, excerpt| {
                    excerpt.gather(
                        device,
                        TableStore::within(
                            &excerpt.shape,
                            buffer.clone(),
                            Storage { owner: EXCERPT },
                            base,
                            excerpt.rows.len(),
                        ),
                    );
                    base + excerpt.words()
                });
                AwaitedTicks::of(device, &buffer)
            }
        }
    }

    fn patch(&self, at: usize, value: u64) -> TickPatch {
        let Strip { column, key } = self.strips[at / self.rows.len()];
        TickPatch {
            column,
            key,
            row: self.rows[at % self.rows.len()],
            value,
        }
    }

    pub fn written<'a>(&'a self, values: &'a [u64]) -> impl Iterator<Item = TickPatch> + 'a {
        values
            .iter()
            .enumerate()
            .map(|(at, &value)| self.patch(at, value))
    }

    pub fn changes<'a>(
        excerpts: impl IntoIterator<Item = &'a Self>,
        held: &SparseTicks,
        after: &[u64],
    ) -> Vec<TickPatch> {
        let excerpts = excerpts.into_iter().collect::<Vec<_>>();
        let starts = starts(excerpts.iter().map(|excerpt| excerpt.ticks()));
        held.changed(after)
            .into_iter()
            .map(|at| {
                let excerpt = starts[1..].partition_point(|&end| end <= at);
                excerpts[excerpt].patch(at - starts[excerpt], after[at])
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        table,
        table::{ColumnMarker, Key, KeyCount},
    };
    use bad_econ_compute::{parallel::columns::patch_words, testing::device};

    const ACCOUNTS: usize = 300;

    pub struct Month;

    impl Key for Month {
        const COUNT: KeyCount = KeyCount::Fixed(90);
    }

    #[table]
    pub struct Account {
        cash: Ticks,
        branch: u32,
        paid: Indexed<Month, Ticks>,
        owed: Ticks,
    }

    fn paid(row: usize, month: usize) -> u64 {
        match (row * 7 + month) % 5 {
            0 => (row as u64 + 1) << (month % 50),
            _ => 0,
        }
    }

    #[test]
    fn excerpts_read_and_amend_only_their_rows_and_columns_on_gpu() -> Result<()> {
        let device = device(64)?;
        let table = TableStore::filled::<Account, AccountMirror, _>(
            &device,
            0..ACCOUNTS,
            |accounts, row, _| {
                accounts.set_cash(row, row as u64 + (1 << 33));
                accounts.set_branch(row, row as u32);
                (0..90).for_each(|month| accounts.set_paid(row, month, paid(row, month)));
                accounts.set_owed(row, 3 * row as u64);
            },
        );
        let rows = (0..ACCOUNTS as u32).rev().step_by(2).collect::<Vec<_>>();
        let balances = Excerpt::new(&table, rows.clone(), |column| {
            [account::cash::ID, account::owed::ID].contains(&column)
        });
        let payments = Excerpt::new(&table, rows.clone(), |column| column == account::paid::ID);
        let vacant = Excerpt::new(&table, Vec::new(), |column| column == account::paid::ID);
        let held = Excerpt::read(&device, &[balances])?.values();
        let balances = Excerpt::new(&table, rows.clone(), |column| {
            [account::cash::ID, account::owed::ID].contains(&column)
        });
        let at = |row: u32| row as usize;
        let expected = rows
            .iter()
            .map(|&row| u64::from(row) + (1 << 33))
            .chain(rows.iter().map(|&row| 3 * u64::from(row)))
            .collect::<Vec<_>>();
        assert_eq!(held, expected);
        let all = [vacant, payments, balances];
        let held = Excerpt::read(&device, &all)?;
        let read = held.values();
        let expected = (0..90)
            .flat_map(|month| rows.iter().map(move |&row| paid(at(row), month)))
            .chain(expected)
            .collect::<Vec<_>>();
        assert_eq!(read, expected);
        let paid_ticks = all[1].ticks();
        let balance = all[2].ticks();
        let mut after = read;
        after[5] = u64::MAX;
        after[rows.len() * 89 + 1] = 12;
        after[paid_ticks..].fill(8);
        let patches = Excerpt::changes(&all, &held, &after);
        assert_eq!(patches.len(), 2 + balance);
        let words = ColumnPatches::grouped(&patches)
            .flat_map(|patches| patches.words(&table))
            .collect::<Vec<_>>();
        patch_words(&device, &table.buffer, &words);
        let accounts = AccountMirror::from(table.download(&device)?);
        (0..ACCOUNTS).for_each(|row| {
            let listed = rows.contains(&(row as u32));
            let amended = |kept: u64| match listed {
                true => 8,
                false => kept,
            };
            assert_eq!(accounts.cash(row), amended(row as u64 + (1 << 33)));
            assert_eq!(accounts.owed(row), amended(3 * row as u64));
            assert_eq!(accounts.branch(row), row as u32);
        });
        assert_eq!(accounts.paid(at(rows[5]), 0), u64::MAX);
        assert_eq!(accounts.paid(at(rows[1]), 89), 12);
        assert_eq!(accounts.paid(at(rows[0]), 5), paid(at(rows[0]), 5));
        Ok(())
    }
}
