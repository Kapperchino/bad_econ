use super::arrange::RowCopy;
use crate::{
    Ticks,
    stream::starts,
    table::{Column, ColumnId, Storage},
    world::{TableShape, TableStore},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        columns::{Places, WordPatch},
        sparse::{AwaitedTicks, SparseTicks},
    },
};

const EXCERPT: &str = "excerpt";

pub struct Excerpt {
    table: TableStore,
    rows: Vec<u32>,
    shape: TableShape,
    starts: Vec<usize>,
}

impl Excerpt {
    pub fn new(table: &TableStore, rows: Vec<u32>, listed: impl Fn(ColumnId) -> bool) -> Self {
        let columns = table.layout.retain(listed);
        let words = <Ticks as Column>::WORDS;
        Self {
            starts: columns
                .spans()
                .iter()
                .flat_map(|span| {
                    assert!(
                        span.words as usize == words,
                        "{}::{} holds no amount",
                        span.column.table,
                        span.column.name
                    );
                    (0..span.keys() as usize).map(|key| span.start as usize + key * words)
                })
                .collect(),
            shape: TableShape {
                schema: table.schema.clone(),
                layout: columns.packed(),
            },
            table: table.clone(),
            rows,
        }
    }

    pub fn ticks(&self) -> usize {
        self.rows.len() * self.starts.len()
    }

    fn words(&self) -> usize {
        self.ticks() * <Ticks as Column>::WORDS
    }

    fn gather(&self, device: &Device, target: TableStore) {
        RowCopy {
            source: &self.table,
            target: &target,
            rows: self.rows.len(),
            places: Places::From(&device.tensor(&self.rows)),
        }
        .run(device);
    }

    pub fn read(device: &Device, excerpts: &[Self]) -> Result<SparseTicks> {
        Self::request(device, excerpts).read(device)
    }

    pub fn request(device: &Device, excerpts: &[Self]) -> AwaitedTicks {
        let held = || excerpts.iter().filter(|excerpt| excerpt.ticks() > 0);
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

    fn patch(&self, at: usize, value: u64) -> [WordPatch; 2] {
        let width = <Ticks as Column>::WORDS;
        let row = self.rows[at % self.rows.len()] as usize;
        let start = self.starts[at / self.rows.len()];
        let word = self.table.base + start * self.table.stride + row * width;
        [
            WordPatch {
                at: word as u32,
                value: value as u32,
            },
            WordPatch {
                at: word as u32 + 1,
                value: (value >> u32::BITS) as u32,
            },
        ]
    }

    pub fn written<'a>(&'a self, values: &'a [u64]) -> impl Iterator<Item = WordPatch> + 'a {
        values
            .iter()
            .enumerate()
            .flat_map(|(at, &value)| self.patch(at, value))
    }

    pub fn changes(excerpts: &[Self], held: &SparseTicks, after: &[u64]) -> Vec<WordPatch> {
        let starts = starts(excerpts.iter().map(Self::ticks));
        held.changed(after)
            .into_iter()
            .flat_map(|at| {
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
        assert_eq!(patches.len(), 2 * (2 + balance));
        patch_words(&device, &table.buffer, &patches);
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
