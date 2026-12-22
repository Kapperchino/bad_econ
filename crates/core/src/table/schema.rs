use super::{Column, ColumnId, ColumnSpan, Extents, KeyCount, Measure, Mirror, TableLayout};
use crate::{
    near::Sight,
    policy::{Policy, PolicyEntry},
};
use bad_econ_compute::system::{Reach, Touch};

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

#[derive(Clone, Debug)]
pub struct ColumnSchema {
    pub id: ColumnId,
    pub words: u32,
    pub extents: [KeyCount; 2],
    pub link: Option<LinkSchema>,
    pub policies: Vec<PolicyEntry>,
    pub opening: Opening,
    pub identity: Identity,
    pub measure: Measure,
    pub sight: Option<Sight>,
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
            extents,
            link,
            policies: Vec::new(),
            opening: Opening::Derived,
            identity: Identity::None,
            measure: C::MEASURE,
            sight: None,
        }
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
}

impl TableSchema {
    pub fn rows<T: TableName>() -> Self {
        Self {
            name: T::NAME,
            spare_percent: 0,
            relation: None,
            columns: Vec::new(),
            runs: Vec::new(),
        }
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

    pub fn layout(&self, extents: &Extents) -> TableLayout {
        let layout = TableLayout::new(self.columns.iter().scan(0, |start, column| {
            let [outer, inner] = column.extents.map(|count| extents.count(count));
            let span = ColumnSpan {
                column: column.id,
                start: *start,
                words: column.words,
                outer,
                inner,
            };
            *start += span.row_words();
            Some(span)
        }));
        self.runs.iter().for_each(|run| run.check(&layout));
        layout
    }

    pub fn capacity(&self, rows: usize) -> usize {
        (rows + rows * self.spare_percent as usize / 100)
            .max(1)
            .next_multiple_of(ROW_ALIGNMENT)
    }
}
