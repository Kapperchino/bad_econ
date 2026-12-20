use super::{PendingRecord, RegistrySource, request::RequestKind};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        columns::WordPatch,
        sparse::{AwaitedTicks, SparseTicks},
    },
};
use bad_econ_core::{
    operator::{Excerpt, RowMask},
    table::{ColumnId, ColumnMarker},
    world::TableStore,
};
use bad_econ_domain::Field;
use bad_econ_world::tables::{actor, field_column, field_columns};

const STAGED_TICK_BYTES: u64 = 16;
const DELIVERIES: [ColumnId; 2] = [actor::shipments::ID, actor::awaiting_cartage::ID];

pub(super) fn living_rows(
    source: RegistrySource<'_>,
    requests: &[PendingRecord],
) -> Result<RowMask> {
    match requests
        .iter()
        .any(|record| record.request.is(RequestKind::Estate))
    {
        true => RowMask::holding(
            &source.world.device,
            source.actors(),
            field_column(Field::LivingMembers),
        ),
        false => Ok(RowMask::default()),
    }
}

pub(super) fn accounts(actors: &TableStore, rows: Vec<u32>) -> Excerpt {
    Excerpt::new(actors, rows, |column| field_columns().contains(&column))
}

pub(super) struct StagedRows {
    excerpts: [Excerpt; 2],
}

impl StagedRows {
    pub(super) fn new(
        source: RegistrySource<'_>,
        rows: &[usize],
        delivering: &[usize],
        purpose: &str,
    ) -> Result<Self> {
        let actors = source.actors();
        let words = |rows: &[usize]| rows.iter().map(|&row| row as u32).collect::<Vec<_>>();
        let staged = Self {
            excerpts: [
                accounts(actors, words(rows)),
                Excerpt::new(actors, words(delivering), |column| {
                    DELIVERIES.contains(&column)
                }),
            ],
        };
        source
            .world
            .device
            .admit(purpose, staged.ticks() as u64 * STAGED_TICK_BYTES)?;
        Ok(staged)
    }

    pub(super) fn ticks(&self) -> usize {
        self.excerpts.iter().map(Excerpt::ticks).sum()
    }

    pub(super) fn request(&self, device: &Device) -> AwaitedTicks {
        Excerpt::request(device, &self.excerpts)
    }

    pub(super) fn changes(&self, held: &SparseTicks, after: &[u64]) -> Vec<WordPatch> {
        Excerpt::changes(&self.excerpts, held, after)
    }
}
