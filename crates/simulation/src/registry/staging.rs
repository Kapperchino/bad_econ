use super::{PendingRecord, RegistrySource, request::RequestKind};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::sparse::{AwaitedTicks, SparseTicks},
};
use bad_econ_core::{
    operator::{Excerpt, RowMask, TickPatch},
    table::{ColumnId, ColumnMarker, TableName},
};
use bad_econ_world::{
    tables::{Actor, actor, base_cells},
    world::World,
};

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
            &source.world.column_store(actor::living_members::ID),
            actor::living_members::ID,
        ),
        false => Ok(RowMask::default()),
    }
}

pub(crate) fn accounts(world: &World, rows: Vec<u32>) -> Excerpt {
    let listed = |column| base_cells().iter().any(|cell| cell.column == column);
    world.excerpt(Actor::NAME, rows, listed)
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
        let words = |rows: &[usize]| rows.iter().map(|&row| row as u32).collect::<Vec<_>>();
        let staged = Self {
            excerpts: [
                accounts(source.world, words(rows)),
                source
                    .world
                    .excerpt(Actor::NAME, words(delivering), |column| {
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

    pub(super) fn changes(&self, held: &SparseTicks, after: &[u64]) -> Vec<TickPatch> {
        Excerpt::changes(&self.excerpts, held, after)
    }
}
