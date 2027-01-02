use crate::{
    gift::AtomicWords,
    operator::{Trade, TradeRows},
    settlement::{Invoice, invoice},
    stream::{FieldMarker, FieldSpan, Record, StreamInput, StreamStore, Words},
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{Column, Domain, LinksTo},
};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::{
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    system::{AsBufferArg, FrameArg, Gathering, InstanceArgument, TallyId, TallyUse},
};
use std::{any::type_name, marker::PhantomData};

pub trait List: 'static {
    type Row: Record;
}

fn id<L: List>() -> TallyId {
    TallyId {
        name: type_name::<L>(),
        gathering: Gathering::List {
            words: L::Row::WORDS,
        },
    }
}

#[derive(KernelType)]
struct Slots<R: 'static> {
    words: Words,
    capacity: u32,
    flags: u32,
    #[fixed]
    record: PhantomData<R>,
}

#[device_fn]
impl<R: Record> Slots<R> {
    #[allow(dead_code)]
    fn over(input: &StreamInput) -> Slots<R> {
        Slots::<R> {
            words: input.words.clone(),
            capacity: input.capacity,
            flags: input.flags,
            record: comptime!(PhantomData),
        }
    }

    fn holds(&self, at: u32) -> bool {
        self.fits(at) && self.words.get(at) != 0
    }

    fn fits(&self, at: u32) -> bool {
        at < self.capacity
    }

    fn load(&self, at: u32) -> R {
        R::load(&self.words.window(self.flags), self.capacity, at)
    }

    fn reach<F: FieldMarker<Record = R>>(&self, first: u32, last: u32, value: u32) -> u32 {
        let probe = FieldProbe {
            words: self.words.window(self.flags),
            first: comptime!(FieldSpan::of::<F>().start) * self.capacity,
            value,
            domain: comptime!(<F::Value as Column>::domain()),
        };
        partition_point::<FieldProbe>(&probe, first, last)
    }

    fn store(&mut self, at: u32, record: R) {
        let mut records = self.words.window(self.flags);
        R::store(&mut records, self.capacity, at, record);
        self.words.set(at, 1u32);
    }

    fn strike(&mut self, at: u32) {
        self.words.set(at, 0u32);
    }
}

#[derive(KernelType)]
pub struct Listing<L: List> {
    slots: Slots<L::Row>,
    at: u32,
}

#[device_fn]
impl<L: List> Listing<L> {
    #[allow(dead_code)]
    fn open(input: &StreamInput, at: u32) -> Listing<L> {
        let mut slots = Slots::<L::Row>::over(input);
        slots.strike(at);
        Listing::<L> { slots, at }
    }

    pub fn list(&mut self, row: L::Row) {
        self.slots.store(self.at, row);
    }
}

impl<L: List> SystemParam for Listing<L> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Posts(id::<L>())]
    }

    fn stand_ins() -> StandIns {
        StreamInput::stand_ins(type_name::<L>())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Listing::<L>::__expand_open(
            unit.scope,
            &unit.arguments.read::<StreamInput>(type_name::<L>()),
            unit.place().item,
        )
    }
}

#[derive(KernelType, KernelArgs, FrameArg)]
pub struct ManyInput {
    words: Words,
    added: AtomicWords,
    capacity: u32,
    flags: u32,
}

impl ManyInput {
    pub(crate) fn argument(name: &str, rows: &StreamStore, added: &GpuBuffer) -> InstanceArgument {
        InstanceArgument::of::<Self>(
            name,
            ManyInputLaunch {
                words: rows.words.buffer_arg(),
                added: added.buffer_arg(),
                capacity: rows.capacity as u32,
                flags: rows.records_start() as u32,
            },
        )
    }

    fn stand_ins(name: &str) -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            name,
            ManyInputCompilationArg {
                words: Words::standing(),
                added: Words::standing(),
                capacity: Default::default(),
                flags: Default::default(),
            },
        )])
    }
}

#[derive(KernelType)]
pub struct ListMany<L: List> {
    slots: Slots<L::Row>,
    added: AtomicWords,
}

#[device_fn]
impl<L: List> ListMany<L> {
    #[allow(dead_code)]
    fn over(input: &ManyInput) -> ListMany<L> {
        ListMany::<L> {
            slots: Slots::<L::Row> {
                words: input.words.clone(),
                capacity: input.capacity,
                flags: input.flags,
                record: comptime!(PhantomData),
            },
            added: input.added.clone(),
        }
    }

    pub fn list(&mut self, row: L::Row) {
        let at = self.added[0].fetch_add(1u32);
        if self.slots.fits(at) {
            self.slots.store(at, row);
        }
    }
}

impl<L: List> SystemParam for ListMany<L> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Posts(TallyId {
            name: type_name::<L>(),
            gathering: Gathering::Many {
                words: L::Row::WORDS,
            },
        })]
    }

    fn stand_ins() -> StandIns {
        ManyInput::stand_ins(type_name::<L>())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        ListMany::<L>::__expand_over(
            unit.scope,
            &unit.arguments.read::<ManyInput>(type_name::<L>()),
        )
    }
}

#[derive(KernelType)]
pub struct Listed<L: List> {
    slots: Slots<L::Row>,
}

#[device_fn]
impl<L: List> Listed<L> {
    #[allow(dead_code)]
    fn over(input: &StreamInput) -> Listed<L> {
        Listed::<L> {
            slots: Slots::<L::Row>::over(input),
        }
    }

    pub fn capacity(&self) -> u32 {
        self.slots.capacity
    }

    pub fn holds(&self, at: u32) -> bool {
        self.slots.holds(at)
    }

    pub fn at(&self, at: u32) -> L::Row {
        self.slots.load(at)
    }
}

#[device_fn]
impl<L: List<Row = Trade>> Listed<L> {
    pub fn trades(&self) -> TradeRows {
        TradeRows::new(
            &self.slots.words.window(self.slots.flags),
            self.slots.capacity,
        )
    }
}

#[derive(KernelType)]
pub struct Invoices {
    slots: Slots<Invoice>,
}

#[device_fn]
impl<L: List<Row = Invoice>> Listed<L> {
    pub fn invoices(&self) -> Invoices {
        Invoices {
            slots: Slots::<Invoice> {
                words: self.slots.words.clone(),
                capacity: self.slots.capacity,
                flags: self.slots.flags,
                record: comptime!(PhantomData),
            },
        }
    }
}

#[device_fn]
impl Invoices {
    pub fn at(&self, row: u32) -> Invoice {
        self.slots.load(row)
    }

    pub fn trade(&self, row: u32) -> Trade {
        self.at(row).trade()
    }

    pub fn first(&self, claim: u32) -> u32 {
        self.slots
            .reach::<invoice::claim>(0u32, self.slots.capacity, claim)
    }

    pub fn leads(&self, row: u32) -> bool {
        let mut first = self.slots.holds(row);
        if first {
            let claim = self.at(row).claim;
            first = claim != comptime!(u32::MAX)
                && (row == 0 || self.at(max(1u32, row) - 1).claim != claim);
        }
        first
    }

    pub fn holds(&self, row: u32, claim: u32) -> bool {
        let mut same = false;
        if self.slots.holds(row) {
            same = claim != comptime!(u32::MAX) && self.at(row).claim == claim;
        }
        same
    }
}

impl<L: List> List for Packed<L> {
    type Row = L::Row;
}

#[derive(KernelType)]
struct FieldProbe {
    words: Words,
    first: u32,
    value: u32,
    #[fixed]
    domain: Domain,
}

#[device_fn]
impl SortedProbe for FieldProbe {
    fn precedes(&self, index: u32) -> bool {
        let stored = self.words.get(self.first + index);
        match comptime!(self.domain) {
            Domain::Links(_) => stored <= self.value,
            Domain::Rows(_)
            | Domain::Codes(_)
            | Domain::Unbounded
            | Domain::Ordered { .. }
            | Domain::Ranked { .. } => stored < self.value,
        }
    }
}

#[derive(KernelType)]
pub struct Queue {
    first: u32,
    length: u32,
    lead: u32,
}

#[device_fn]
impl Queue {
    pub fn length(&self) -> u32 {
        self.length
    }

    pub fn place(&self, turn: u32) -> u32 {
        self.first + (self.lead + turn) % self.length
    }
}

#[derive(KernelType)]
pub struct Packed<L: List> {
    slots: Slots<L::Row>,
    count: u32,
}

#[device_fn]
impl<L: List> Packed<L> {
    #[allow(dead_code)]
    fn over(input: &StreamInput) -> Packed<L> {
        Packed::<L> {
            slots: Slots::<L::Row>::over(input),
            count: input.words.get(input.count_word),
        }
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn queue<By, Seat>(&self, key: u32, from: u32) -> Queue
    where
        By: FieldMarker<Record = L::Row, Value: LinksTo>,
        Seat: FieldMarker<Record = L::Row, Value: Column<Host = u32>>,
    {
        let first = self.slots.reach::<By>(0u32, self.count, key);
        let last = self.slots.reach::<By>(first, self.count, key + 1);
        Queue {
            first,
            length: last - first,
            lead: self.slots.reach::<Seat>(first, last, from) - first,
        }
    }

    pub fn at(&self, at: u32) -> L::Row {
        self.slots.load(at)
    }
}

impl<L: List> SystemParam for Packed<L> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Reads(id::<Self>())]
    }

    fn stand_ins() -> StandIns {
        StreamInput::stand_ins(type_name::<Self>())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Packed::<L>::__expand_over(
            unit.scope,
            &unit.arguments.read::<StreamInput>(type_name::<Self>()),
        )
    }
}

impl<L: List> SystemParam for Listed<L> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Reads(id::<L>())]
    }

    fn stand_ins() -> StandIns {
        StreamInput::stand_ins(type_name::<L>())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Listed::<L>::__expand_over(
            unit.scope,
            &unit.arguments.read::<StreamInput>(type_name::<L>()),
        )
    }
}
