use super::{
    Column, ColumnId, ColumnSpan, Extents, KeyCount, Measure, Mirror, TableLayout, Width,
    part::Home,
};
use crate::{
    near::Sight,
    policy::{Policy, PolicyEntry},
};
use bad_econ_compute::{
    storage::layout::TICK_WORDS,
    system::{Reach, Touch},
};
use std::collections::BTreeSet;

const ROW_ALIGNMENT: usize = 64;

pub trait TableName: 'static {
    const NAME: &'static str;
}

pub fn column_of<T: TableName>(column: ColumnId) -> ColumnId {
    assert!(
        column.table == T::NAME,
        "{}::{} is not a column of {}",
        column.table,
        column.name,
        T::NAME
    );
    column
}

pub trait Table: TableName {
    type Mirror: From<Mirror> + Into<Mirror>;

    fn schema() -> TableSchema;
}

pub trait Extension: 'static {
    type Table: Table;

    fn columns() -> Vec<ColumnSchema>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Removal {
    Clear,
    Heir,
    Fault,
    Drop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LinkSchema {
    pub target: &'static str,
    pub removal: Removal,
    pub bias: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelationSchema {
    pub source: &'static str,
    pub target: &'static str,
    pub slots: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PartSchema {
    pub name: &'static str,
    pub seats: &'static str,
    pub taken: &'static str,
    pub standing: Option<&'static str>,
}

impl PartSchema {
    pub fn seat(&self) -> ColumnId {
        ColumnId {
            table: self.seats,
            name: "seat",
        }
    }

    pub fn count(&self) -> ColumnId {
        ColumnId {
            table: self.taken,
            name: "count",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ColumnSchema {
    pub id: ColumnId,
    pub words: u32,
    pub width: Width,
    pub extents: [KeyCount; 2],
    pub link: Option<LinkSchema>,
    pub policies: Vec<PolicyEntry>,
    pub opening: Opening,
    pub identity: Identity,
    pub measure: Measure,
    pub sight: Option<Sight>,
    pub part: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Identity {
    None,
    Assigned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opening {
    Supplied,
    Derived,
}

impl ColumnSchema {
    pub fn new<C: Column>(id: ColumnId, extents: [KeyCount; 2], link: Option<LinkSchema>) -> Self {
        Self {
            id,
            words: C::WORDS as u32,
            width: Width::Whole,
            extents,
            link,
            policies: Vec::new(),
            opening: Opening::Derived,
            identity: Identity::None,
            measure: C::MEASURE,
            sight: None,
            part: None,
        }
    }

    pub fn part(mut self, part: &'static str) -> Self {
        let dropped = self.link.is_some_and(|link| link.removal == Removal::Drop);
        assert!(
            self.identity == Identity::None && !dropped,
            "{}::{} decides whether its row lives, so it cannot lie in {part}",
            self.id.table,
            self.id.name
        );
        self.part = Some(part);
        self
    }

    pub fn narrow(mut self) -> Self {
        assert!(
            self.identity == Identity::None
                && self.measure == Measure::Amount
                && self.words as usize == TICK_WORDS,
            "{}::{} holds no amount that could lie in one word",
            self.id.table,
            self.id.name
        );
        self.width = Width::Narrow;
        self
    }

    pub fn sight(mut self, sight: Sight) -> Self {
        self.sight = Some(sight);
        self
    }

    pub fn opening(mut self) -> Self {
        self.opening = Opening::Supplied;
        self
    }

    pub fn identity(mut self) -> Self {
        self.identity = Identity::Assigned;
        self.opening()
    }

    pub fn policy<P: Policy>(mut self) -> Self {
        self.policies.push(PolicyEntry::of::<P>());
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Run {
    pub name: &'static str,
    pub columns: &'static [ColumnId],
}

impl Run {
    pub fn first(&self) -> ColumnId {
        self.columns[0]
    }

    fn check(&self, layout: &TableLayout) {
        let spans = self
            .columns
            .iter()
            .map(|&column| layout.span(column))
            .collect::<Vec<_>>();
        let single = spans.iter().all(|span| span.keys() == 1);
        let adjoining = spans.windows(2).all(|pair| {
            pair[1].words == pair[0].words && pair[1].start == pair[0].start + pair[0].words
        });
        assert!(
            single && adjoining && !spans.is_empty(),
            "the run {} is not a block of single cells of one width side by side",
            self.name
        );
    }
}

#[derive(Clone, Debug)]
pub struct TableSchema {
    pub name: &'static str,
    pub spare_percent: u32,
    pub relation: Option<RelationSchema>,
    pub columns: Vec<ColumnSchema>,
    pub runs: Vec<Run>,
    pub parts: Vec<PartSchema>,
}

impl TableSchema {
    pub fn rows<T: TableName>() -> Self {
        Self {
            name: T::NAME,
            spare_percent: 0,
            relation: None,
            columns: Vec::new(),
            runs: Vec::new(),
            parts: Vec::new(),
        }
    }

    pub fn counter(column: ColumnId) -> Self {
        Self {
            name: column.table,
            spare_percent: 0,
            relation: None,
            columns: vec![ColumnSchema::new::<u32>(
                column,
                [1u32.into(), 1u32.into()],
                None,
            )],
            runs: Vec::new(),
            parts: Vec::new(),
        }
    }

    pub fn part(&self, part: &PartSchema) -> Self {
        let columns = self.columns.iter();
        Self {
            name: part.name,
            spare_percent: 0,
            relation: None,
            columns: columns
                .filter(|column| column.part == Some(part.name))
                .map(|column| ColumnSchema {
                    part: None,
                    policies: Vec::new(),
                    ..column.clone()
                })
                .collect(),
            runs: self.runs_in(Some(part.name)).copied().collect(),
            parts: Vec::new(),
        }
    }

    fn runs_in(&self, part: Option<&'static str>) -> impl Iterator<Item = &Run> {
        self.runs.iter().filter(move |run| {
            self.column(run.first())
                .is_some_and(|column| column.part == part)
        })
    }

    pub fn index(&self, column: ColumnId, key: u32) -> u32 {
        let extents = Extents::assumed();
        let parts = self
            .parts
            .iter()
            .map(|part| self.part(part).layout(&extents))
            .collect::<Vec<_>>();
        let home = Home::of(&parts, column);
        let layout = self.layout(&extents);
        home.index(home.layout(&layout, &parts).ordinal(column, key))
    }

    pub fn together(&self, columns: &BTreeSet<ColumnId>) -> BTreeSet<ColumnId> {
        let joined = self
            .runs
            .iter()
            .filter(|run| run.columns.iter().any(|column| columns.contains(column)))
            .flat_map(|run| run.columns.iter().copied())
            .chain(columns.iter().copied())
            .collect::<BTreeSet<_>>();
        match joined.len() == columns.len() {
            true => joined,
            false => self.together(&joined),
        }
    }

    pub fn holding_whole(&self, layout: &TableLayout, columns: &BTreeSet<ColumnId>) -> TableLayout {
        let whole = self.together(columns);
        let widths = layout.held(|column| match whole.contains(&column) {
            true => Width::Whole,
            false => layout.span(column).width,
        });
        self.runs
            .iter()
            .filter(|run| widths.lists(run.first()))
            .for_each(|run| run.check(&widths));
        widths
    }

    pub fn stored(&self) -> impl Iterator<Item = &ColumnSchema> {
        self.columns.iter().filter(|column| column.part.is_none())
    }

    pub fn touches(&self) -> Vec<Touch> {
        self.columns
            .iter()
            .map(|column| Touch {
                column: column.id,
                reach: Reach::Any,
            })
            .collect()
    }

    pub fn column(&self, id: ColumnId) -> Option<&ColumnSchema> {
        self.columns.iter().find(|column| column.id == id)
    }

    fn laid<'a>(columns: impl Iterator<Item = &'a ColumnSchema>, extents: &Extents) -> TableLayout {
        TableLayout::new(columns.scan(0, |start, column| {
            let [outer, inner] = column.extents.map(|count| extents.count(count));
            let span = ColumnSpan {
                column: column.id,
                start: *start,
                words: column.words,
                width: Width::Whole,
                outer,
                inner,
            }
            .held(extents.width(column));
            *start += span.row_words();
            Some(span)
        }))
    }

    pub fn layout(&self, extents: &Extents) -> TableLayout {
        let layout = Self::laid(self.stored(), extents);
        self.runs_in(None).for_each(|run| run.check(&layout));
        layout
    }

    pub fn logical(&self, extents: &Extents) -> TableLayout {
        Self::laid(self.columns.iter(), extents)
    }

    pub fn capacity(&self, rows: usize) -> usize {
        (rows + rows * self.spare_percent as usize / 100)
            .max(1)
            .next_multiple_of(ROW_ALIGNMENT)
    }
}
