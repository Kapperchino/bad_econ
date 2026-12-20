use super::TableStore;
use crate::table::{ColumnId, Mirror, Table, TableLayout};
use anyhow::Result;
use bad_econ_compute::{Device, gpu::device::WordRange};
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

fn joined(mut runs: Vec<Range<usize>>, next: Range<usize>) -> Vec<Range<usize>> {
    match runs.last_mut() {
        Some(last) if last.end == next.start => last.end = next.end,
        _ => runs.push(next),
    }
    runs
}

impl<'a> Request<'a> {
    pub fn new<P: IntoIterator<Item = WordRange<'a>>>(
        table: &'a TableStore,
        columns: &[ColumnId],
        pieces: impl Fn(Range<usize>) -> P,
    ) -> Self {
        let layout = table.layout.retain(|column| columns.contains(&column));
        let cells = layout.spans().iter().map(|span| table.cells(span));
        let runs = cells.fold(Vec::new(), joined);
        Self {
            pieces: runs.into_iter().flat_map(pieces).collect(),
            layout: layout.packed(),
            table,
        }
    }

    fn mirror(&self, pieces: impl Iterator<Item = Vec<u32>>) -> Mirror {
        Mirror {
            words: pieces
                .reduce(|mut words, piece| {
                    words.extend(piece);
                    words
                })
                .unwrap_or_default(),
            layout: self.layout.clone(),
            stride: self.table.stride,
            rows: self.table.rows,
        }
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

    pub fn table<T: Table>(&mut self) -> T::Mirror {
        self.mirrors
            .remove(T::NAME)
            .unwrap_or_else(|| panic!("no column of {} was read", T::NAME))
            .into()
    }
}
