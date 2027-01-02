use super::{
    Column, ColumnId, ColumnSpan, Extents, Key, KeyCount, KeySet, Measure, Mirror, Subset,
    TableLayout, Width, part::Homes,
};
use crate::{
    near::Sight,
    policy::{Policy, PolicyEntry},
};
use bad_econ_compute::{
    storage::layout::TICK_WORDS,
    system::{Reach, Touch, row},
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
    pub store: &'static str,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub part: &'static str,
    pub keys: KeySet,
}

#[derive(Clone, Debug)]
pub struct ColumnSchema {
    pub value_type: std::any::TypeId,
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
    pub keys: KeySet,
    pub share: Option<Share>,
    pub show: fn(&[u32]) -> String,
}

fn shown<C: Column>(words: &[u32]) -> String {
    format!("{:?}", C::decode(words))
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
            value_type: std::any::TypeId::of::<C>(),
            words: C::WORDS as u32,
            width: Width::Whole,
            extents,
            link,
            policies: Vec::new(),
            opening: Opening::Derived,
            identity: Identity::None,
            measure: C::MEASURE,
            sight: None,
            keys: KeySet::Every,
            share: None,
            show: shown::<C>,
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
        self.share = Some(Share {
            part,
            keys: KeySet::Every,
        });
        self
    }

    pub fn shared<K: Key, S: Subset<K>>(self, part: &'static str) -> Self {
        let fits = matches!(K::COUNT, KeyCount::Fixed(..=u32::BITS));
        let numeric = self.measure == Measure::Count
            || (self.measure == Measure::Amount && self.words as usize == TICK_WORDS);
        assert!(
            fits && numeric,
            "{}::{} holds no amounts whose keys could lie in two places",
            self.id.table,
            self.id.name
        );
        Self {
            share: Some(Share {
                part,
                keys: S::KEYS,
            }),
            ..self.part(part)
        }
    }

    pub fn own_keys(&self) -> Option<KeySet> {
        match self.share {
            None => Some(self.keys),
            Some(share) => share.keys.rest(),
        }
    }

    fn in_part(&self, part: &PartSchema) -> Option<Self> {
        self.share
            .filter(|share| share.part == part.name)
            .map(|share| Self {
                share: None,
                keys: share.keys,
                policies: Vec::new(),
                ..self.clone()
            })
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
    pub fn row_kind(&self, cell: row::Cell) -> Option<row::Kind> {
        use std::any::TypeId;
        let column = self.column(ColumnId {
            table: self.name,
            name: cell.name,
        })?;
        (column.share.is_none() && column.keys == KeySet::Every).then_some(())?;
        match (cell.index, column.link) {
            (row::Index::Reference(target), Some(link))
                if link.target == target && link.bias == 0 =>
            {
                Some(row::Kind::Word)
            }
            (row::Index::Reference(_), _) | (_, Some(_)) => None,
            (_, None) => match column.value_type {
                ty if ty == TypeId::of::<u32>() => Some(row::Kind::Word),
                ty if ty == TypeId::of::<u64>() => Some(row::Kind::Wide),
                _ => None,
            },
        }
    }

    fn empty(name: &'static str) -> Self {
        Self {
            name,
            spare_percent: 0,
            relation: None,
            columns: Vec::new(),
            runs: Vec::new(),
            parts: Vec::new(),
        }
    }

    pub fn rows<T: TableName>() -> Self {
        Self::empty(T::NAME)
    }

    pub fn counter(column: ColumnId) -> Self {
        Self {
            columns: vec![ColumnSchema::new::<u32>(
                column,
                [1u32.into(), 1u32.into()],
                None,
            )],
            ..Self::empty(column.table)
        }
    }

    pub fn part(&self, part: &PartSchema) -> Self {
        let columns = self.columns.iter();
        Self {
            columns: columns.filter_map(|column| column.in_part(part)).collect(),
            runs: self.runs_in(Some(part.name)).copied().collect(),
            ..Self::empty(part.name)
        }
    }

    fn runs_in(&self, part: Option<&'static str>) -> impl Iterator<Item = &Run> {
        self.runs.iter().filter(move |run| {
            self.column(run.first())
                .is_some_and(|column| column.share.map(|share| share.part) == part)
        })
    }

    pub fn index(&self, column: ColumnId, key: u32) -> u32 {
        let extents = Extents::assumed();
        let parts = self
            .parts
            .iter()
            .map(|part| self.part(part).layout(&extents))
            .collect::<Vec<_>>();
        let home = Homes::of(&parts, column).of_key(key);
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

    fn laid<'a>(
        columns: impl Iterator<Item = (&'a ColumnSchema, KeySet)>,
        extents: &Extents,
    ) -> TableLayout {
        TableLayout::new(columns.scan(0, |start, (column, kept)| {
            let [outer, inner] = column.extents.map(|count| extents.count(count));
            let span = ColumnSpan {
                column: column.id,
                start: *start,
                words: column.words,
                width: Width::Whole,
                outer,
                inner,
                kept,
            }
            .held(extents.width(column));
            *start += span.row_words();
            Some(span)
        }))
    }

    pub fn layout(&self, extents: &Extents) -> TableLayout {
        let stored = self.columns.iter();
        let stored = stored.filter_map(|column| Some((column, column.own_keys()?)));
        let layout = Self::laid(stored, extents);
        self.runs_in(None).for_each(|run| run.check(&layout));
        layout
    }

    pub fn logical(&self, extents: &Extents) -> TableLayout {
        let columns = self.columns.iter();
        Self::laid(columns.map(|column| (column, KeySet::Every)), extents)
    }

    pub fn capacity(&self, rows: usize) -> usize {
        (rows + rows * self.spare_percent as usize / 100)
            .max(1)
            .next_multiple_of(ROW_ALIGNMENT)
    }
}
