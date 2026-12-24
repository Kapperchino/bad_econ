use super::{Holders, Precision};
use crate::{
    parameters,
    stream::StreamStore,
    table::{ColumnMarker, Extents, LinksTo, Table},
    world::TableStore,
};
use anyhow::Result;
use bad_econ_compute::Device;
use cubecl::prelude::*;
use std::{marker::PhantomData, sync::Arc};

#[parameters]
pub struct Numbering {
    #[cube(comptime)]
    pub precision: Precision,
    pub first: u32,
}

pub struct NumberedList<'a> {
    pub key: usize,
    pub list: &'a StreamStore,
    pub numbering: Numbering,
}

pub struct Pairs<C> {
    precision: Precision,
    keys: usize,
    links: TableStore,
    cells: TableStore,
    column: PhantomData<fn() -> C>,
}

fn firsts(counts: impl Iterator<Item = usize>) -> impl Iterator<Item = u32> {
    counts.scan(0, |next, count| {
        let first = *next;
        *next += count as u32;
        Some(first)
    })
}

impl<C> Pairs<C>
where
    C: ColumnMarker<Table: Table>,
    C::Value: LinksTo<Target: Table>,
{
    pub fn new(device: &Device, rows: usize, keys: usize) -> Self {
        let precision = Precision::of(device, rows);
        let schema = Arc::new(<C::Table as Table>::schema());
        let links = TableStore::unwritten(device, schema, &Extents::default(), rows);
        let most = links.layout.span(C::ID).keys() as usize;
        assert!(keys <= most, "{keys} keys do not fit a column of {most}");
        Self {
            precision,
            keys,
            cells: Self::room(
                device,
                match precision {
                    Precision::Flagged => rows * keys,
                    Precision::Exact => 0,
                },
            ),
            links,
            column: PhantomData,
        }
    }

    fn room(device: &Device, cells: usize) -> TableStore {
        let schema = Arc::new(<<C::Value as LinksTo>::Target as Table>::schema());
        TableStore::unwritten(device, schema, &Extents::default(), cells.max(1))
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn links(&self) -> &TableStore {
        &self.links
    }

    pub fn cells(&self) -> &TableStore {
        &self.cells
    }

    fn numbered(&self, counts: impl Iterator<Item = usize>) -> impl Iterator<Item = Numbering> {
        let precision = self.precision;
        firsts(counts).map(move |first| Numbering { precision, first })
    }

    pub fn by_row(&self) -> impl Iterator<Item = Numbering> {
        self.numbered(std::iter::repeat_n(self.links.rows, self.keys))
    }

    pub fn by_list<'a>(&self, lists: &'a [StreamStore]) -> impl Iterator<Item = NumberedList<'a>> {
        self.numbered(lists.iter().map(|list| list.capacity))
            .zip(lists)
            .enumerate()
            .map(|(key, (numbering, list))| NumberedList {
                key,
                list,
                numbering,
            })
            .filter(|numbered| numbered.list.capacity > 0)
    }

    pub fn list(device: &Device, pairs: &[&Self]) -> Result<Vec<Vec<StreamStore>>> {
        let holders = pairs
            .iter()
            .map(|pairs| Holders {
                table: &pairs.links,
                column: C::ID,
                keys: pairs.keys,
            })
            .collect::<Vec<_>>();
        Holders::list(device, &holders)
    }

    pub fn fitted(self, device: &Device, lists: &[StreamStore]) -> Self {
        match self.precision {
            Precision::Flagged => self,
            Precision::Exact => Self {
                cells: Self::room(device, lists.iter().map(|list| list.capacity).sum()),
                ..self
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Ticks, table,
        table::{Key, KeyCount, Link},
    };
    use bad_econ_compute::testing::device;

    const VISITS: usize = 3;
    const GUESTS: usize = 200;

    pub struct Visit;

    impl Key for Visit {
        const COUNT: KeyCount = KeyCount::Fixed(VISITS as u32);
    }

    #[table]
    pub struct Guest {
        bill: Indexed<Visit, Link<Bill>>,
    }

    #[table]
    pub struct Bill {
        owed: Ticks,
    }

    fn pays(row: usize, visit: usize) -> bool {
        match visit {
            0 => row % 7 == 2,
            1 => false,
            _ => row.is_multiple_of(50),
        }
    }

    #[test]
    fn only_used_pairs_get_a_cell_once_rows_are_counted_on_gpu() -> Result<()> {
        let flagging = device(64)?;
        let mut counting = flagging.clone();
        counting.flagged_rows = 0;
        [
            (flagging, VISITS * GUESTS),
            (counting, GUESTS.div_ceil(7) + 4),
        ]
        .into_iter()
        .try_for_each(|(device, room)| {
            let pairs = Pairs::<guest::bill>::new(&device, GUESTS, VISITS);
            let numberings = pairs.by_row().map(|numbering| numbering.first as usize);
            let numberings = numberings.collect::<Vec<_>>();
            assert_eq!(numberings, [0, GUESTS, 2 * GUESTS]);
            let links = TableStore::filled::<Guest, GuestMirror, _>(
                &device,
                0..GUESTS,
                |guests, row, _| {
                    (0..VISITS)
                        .filter(|&visit| pays(row, visit))
                        .for_each(|visit| guests.set_bill(row, visit, Some(row as u32)));
                },
            );
            let pairs = Pairs { links, ..pairs };
            let lists = Pairs::list(&device, &[&pairs])?.remove(0);
            let pairs = pairs.fitted(&device, &lists);
            assert_eq!(pairs.cells().rows, room);
            let numbered = pairs.by_list(&lists).collect::<Vec<_>>();
            let ends = numbered
                .iter()
                .map(|numbered| numbered.numbering.first as usize + numbered.list.capacity);
            assert_eq!(ends.max(), Some(room));
            assert!(
                numbered
                    .iter()
                    .all(|numbered| (0..GUESTS).any(|row| pays(row, numbered.key))
                        || pairs.precision() == Precision::Flagged)
            );
            Ok(())
        })
    }

    #[test]
    fn fewer_keys_share_the_layout_and_list_only_themselves_on_gpu() -> Result<()> {
        let flagging = device(64)?;
        let mut counting = flagging.clone();
        counting.flagged_rows = 0;
        [flagging, counting].iter().try_for_each(|device| {
            let [every, one] =
                [VISITS, 1].map(|keys| Pairs::<guest::bill>::new(device, GUESTS, keys));
            assert_eq!(one.links().layout, every.links().layout);
            assert_eq!(one.by_row().count(), 1);
            assert_eq!(Pairs::list(device, &[&one])?[0].len(), 1);
            Ok(())
        })
    }
}
