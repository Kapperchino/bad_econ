use super::{PendingRecord, RegistrySource, request::RequestKind, rows::RowSlots};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::sparse::{AwaitedTicks, SparseTicks},
};
use bad_econ_core::{
    operator::{Excerpt, RowMask, TickPatch},
    table::{ColumnId, ColumnMarker, TableName},
};
use bad_econ_domain::{BASE_FIELDS, Field, Good, StateColumn, StateValues};
use bad_econ_world::{
    tables::{Actor, LedgerCell, actor, base_cells},
    world::World,
};
use std::{ops::Range, sync::OnceLock};

const STAGED_TICK_BYTES: u64 = 16;
const UNSTAGED: u64 = 0xdead_beef_dead_beef;
const DELIVERIES: [ColumnId; 2] = [actor::shipments::ID, actor::awaiting_cartage::ID];
const SHARED_FIELDS: [Field; 14] = [
    Field::Cash,
    Field::LivingMembers,
    Field::ParentHousehold,
    Field::InvestmentFirm,
    Field::InvestmentGood,
    Field::EquityInvested,
    Field::MoveDue,
    Field::MoveTarget,
    Field::MoveX,
    Field::MoveY,
    Field::PreviousX,
    Field::PreviousY,
    Field::LandPlots,
    Field::CropWork,
];
const SITE_FIELDS: [Field; 14] = [
    Field::EnterpriseStatus,
    Field::EnterpriseModel,
    Field::OperatingReserve,
    Field::PendingCapacity,
    Field::Price,
    Field::InstalledCapital,
    Field::BusinessOpeningCash,
    Field::BusinessClosingCash,
    Field::IdleDays,
    Field::RentArrears,
    Field::WorkersPerPlot,
    Field::ProjectStatus,
    Field::ConstructionRemaining,
    Field::ConstructionDaysRemaining,
];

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
            source.world.table(Actor::NAME),
            actor::living_members::ID,
        ),
        false => Ok(RowMask::default()),
    }
}

pub(crate) fn accounts(world: &World, rows: Vec<u32>) -> Excerpt {
    Columns::Base.excerpt(world, rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Columns {
    Base,
    Shared,
    Site,
    Private,
    Deliveries { end: usize },
}

impl Columns {
    fn of(column: ColumnId) -> Self {
        static KINDS: OnceLock<[Vec<ColumnId>; 2]> = OnceLock::new();
        let [shared, site] = KINDS.get_or_init(|| {
            let stock = Good::ALL.map(StateColumn::Inventory).map(LedgerCell::of);
            [
                SHARED_FIELDS
                    .map(|field| LedgerCell::of(field).column)
                    .into(),
                SITE_FIELDS
                    .map(LedgerCell::of)
                    .iter()
                    .chain(&stock)
                    .map(|cell| cell.column)
                    .collect(),
            ]
        });
        match (shared.contains(&column), site.contains(&column)) {
            (true, _) => Self::Shared,
            (_, true) => Self::Site,
            _ => Self::Private,
        }
    }

    fn lists(self, column: ColumnId) -> bool {
        match self {
            Self::Base => true,
            Self::Deliveries { .. } => DELIVERIES.contains(&column),
            _ => Self::of(column) == self,
        }
    }

    fn fields(self) -> Vec<usize> {
        match self {
            Self::Deliveries { end } => (BASE_FIELDS..end).collect(),
            _ => base_cells()
                .iter()
                .enumerate()
                .filter(|(_, cell)| self.lists(cell.column))
                .map(|(field, _)| field)
                .collect(),
        }
    }

    fn excerpt(self, world: &World, rows: Vec<u32>) -> Excerpt {
        world.excerpt(Actor::NAME, rows, |column| match self {
            Self::Deliveries { .. } => self.lists(column),
            _ => base_cells().iter().any(|cell| cell.column == column) && self.lists(column),
        })
    }
}

struct Panel {
    excerpt: Excerpt,
    fields: Vec<usize>,
    slots: Vec<Range<usize>>,
    rows: usize,
}

impl Panel {
    fn new(world: &World, columns: Columns, slots: &[usize], rows: &[usize]) -> Self {
        Self {
            excerpt: columns.excerpt(world, slots.iter().map(|&slot| rows[slot] as u32).collect()),
            fields: columns.fields(),
            slots: slots
                .chunk_by(|before, after| before + 1 == *after)
                .map(|run| run[0]..run[0] + run.len())
                .collect(),
            rows: slots.len(),
        }
    }

    fn ticks(&self) -> usize {
        self.fields.len() * self.rows
    }

    fn runs(&self, rows: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        self.fields.iter().flat_map(move |field| {
            self.slots
                .iter()
                .map(move |slots| field * rows + slots.start..field * rows + slots.end)
        })
    }
}

pub(super) struct StagedRows {
    panels: Vec<Panel>,
    rows: usize,
    fields: usize,
}

pub(super) struct Settling<'a> {
    pub selected: &'a RowSlots,
    pub thorough: &'a RowSlots,
    pub ring_end: usize,
}

impl Settling<'_> {
    fn slots(&self, listed: impl Fn(usize) -> bool) -> Vec<usize> {
        self.selected
            .rows()
            .iter()
            .enumerate()
            .filter(|(_, row)| listed(**row))
            .map(|(slot, _)| slot)
            .collect()
    }
}

impl StagedRows {
    pub fn whole(world: &World, rows: &[usize], purpose: &str) -> Result<Self> {
        let slots = (0..rows.len()).collect::<Vec<_>>();
        let panels = vec![Panel::new(world, Columns::Base, &slots, rows)];
        Self::admitted(world, panels, rows.len(), BASE_FIELDS, purpose)
    }

    pub fn settling(source: RegistrySource<'_>, settling: Settling<'_>) -> Result<Self> {
        let RegistrySource { world, metadata } = source;
        let Settling {
            selected,
            thorough,
            ring_end,
        } = settling;
        let rows = selected.rows();
        let sites = settling.slots(|row| metadata.actors.is_firm(row) || thorough.holds(row));
        let private = settling.slots(|row| thorough.holds(row));
        let fields = match private.is_empty() {
            true => BASE_FIELDS,
            false => ring_end,
        };
        let panels = [
            (Columns::Shared, settling.slots(|_| true)),
            (Columns::Site, sites),
            (Columns::Private, private.clone()),
            (Columns::Deliveries { end: ring_end }, private),
        ]
        .into_iter()
        .filter(|(_, slots)| !slots.is_empty())
        .map(|(columns, slots)| Panel::new(world, columns, &slots, rows))
        .collect();
        Self::admitted(world, panels, rows.len(), fields, "settlement staging")
    }

    fn admitted(
        world: &World,
        panels: Vec<Panel>,
        rows: usize,
        fields: usize,
        purpose: &str,
    ) -> Result<Self> {
        let staged = Self {
            panels,
            rows,
            fields,
        };
        world
            .device
            .admit(purpose, staged.ticks() as u64 * STAGED_TICK_BYTES)?;
        Ok(staged)
    }

    pub fn ticks(&self) -> usize {
        self.panels.iter().map(Panel::ticks).sum()
    }

    fn runs(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        self.panels.iter().flat_map(|panel| panel.runs(self.rows))
    }

    pub fn request(&self, device: &Device) -> AwaitedTicks {
        Excerpt::request(device, self.excerpts())
    }

    fn excerpts(&self) -> impl Iterator<Item = &Excerpt> + Clone {
        self.panels.iter().map(|panel| &panel.excerpt)
    }

    pub fn laid(&self, held: &[u64]) -> StateValues {
        let values = StateValues::filled(self.rows * self.fields, UNSTAGED);
        self.runs()
            .fold((values, 0), |(mut values, first), run| {
                let past = first + run.len();
                values.write(run.start, &held[first..past]);
                (values, past)
            })
            .0
    }

    pub fn gathered(&self, values: &StateValues) -> Vec<u64> {
        debug_assert!(self.covers(values), "settlement wrote an unstaged value");
        self.runs()
            .fold(Vec::with_capacity(self.ticks()), |mut gathered, run| {
                values.read_into(run, &mut gathered);
                gathered
            })
    }

    fn covers(&self, values: &StateValues) -> bool {
        let mut staged = vec![false; values.len()];
        self.runs().for_each(|run| staged[run].fill(true));
        values
            .iter()
            .zip(staged)
            .all(|(value, staged)| staged || value == UNSTAGED)
    }

    pub fn changes(&self, held: &SparseTicks, after: &[u64]) -> Vec<TickPatch> {
        Excerpt::changes(self.excerpts(), held, after)
    }
}
