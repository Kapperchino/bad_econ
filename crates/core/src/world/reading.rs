use super::{Partition, TableStore};
use crate::table::{ColumnId, Mirror, Table, TableLayout};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::device::{WordRange, joined},
};
use std::{collections::BTreeMap, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    Live,
    Audited,
}

pub(super) struct Request<'a> {
    table: &'a TableStore,
    layout: TableLayout,
    pieces: Vec<WordRange<'a>>,
}

impl<'a> Request<'a> {
    pub fn new<P: IntoIterator<Item = WordRange<'a>>>(
        table: &'a TableStore,
        columns: &[ColumnId],
        pieces: impl Fn(Range<usize>) -> P,
    ) -> Self {
        let listed = |column| columns.contains(&column);
        let runs = table.cells_of(listed).fold(Vec::new(), joined);
        Self {
            pieces: runs.into_iter().flat_map(pieces).collect(),
            layout: table.layout.retain(listed).packed(),
            table,
        }
    }

    fn mirror(&self, pieces: impl Iterator<Item = Vec<u32>>) -> Mirror {
        let words = pieces.reduce(|mut words, piece| {
            words.extend(piece);
            words
        });
        Mirror::unpacked(
            &self.layout,
            self.table.stride,
            self.table.rows,
            words.unwrap_or_default(),
        )
    }
}

pub struct Readings {
    mirrors: BTreeMap<&'static str, Mirror>,
}

impl Readings {
    pub(super) fn read(device: &Device, requests: &[Request<'_>]) -> Result<Self> {
        let pieces = requests.iter().flat_map(|request| &request.pieces);
        let pieces = pieces.copied().collect::<Vec<_>>();
        let mut words = device.read_pieces(&pieces)?.into_iter();
        Ok(Self {
            mirrors: requests
                .iter()
                .map(|request| {
                    let read = words.by_ref().take(request.pieces.len());
                    (request.table.schema.name, request.mirror(read))
                })
                .collect(),
        })
    }

    pub(super) fn joined(
        mut self,
        partition: &Partition,
        logical: impl Fn(&str) -> Option<TableLayout>,
    ) -> Self {
        let cells = self.mirror(partition.part.name);
        let seats = self.mirror(partition.part.seats);
        let table = partition.table();
        let own = self.mirror(table);
        let logical = logical(table).expect("a divided table");
        self.mirrors
            .insert(table, partition.joined(&own, &cells, &seats, &logical));
        self
    }

    pub(super) fn mirror(&mut self, name: &str) -> Mirror {
        self.mirrors
            .remove(name)
            .unwrap_or_else(|| panic!("no column of {name} was read"))
    }

    pub fn table<T: Table>(&mut self) -> T::Mirror {
        self.mirror(T::NAME).into()
    }
}
