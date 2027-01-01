use std::{
    any::{Any, type_name},
    fmt,
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColumnId {
    pub table: &'static str,
    pub name: &'static str,
}

impl fmt::Display for ColumnId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}::{}", self.table, self.name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NumericKey {
    Unsigned,
    Signed,
    Wide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TieKey {
    pub column: ColumnId,
    pub kind: NumericKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RankOrder {
    Lowest,
    Highest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
    Ranked {
        order: RankOrder,
        limit: u32,
        gate: Option<ColumnId>,
    },
    Ordered {
        key: NumericKey,
        tie: Option<TieKey>,
    },
    Unbounded,
    Codes(u32),
    Rows(&'static str),
    Links(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IndexId {
    pub column: ColumnId,
    pub domain: Domain,
}

impl IndexId {
    pub fn columns(&self) -> impl Iterator<Item = ColumnId> {
        let tie = match self.domain {
            Domain::Ordered { tie, .. } => tie.map(|t| t.column),
            Domain::Ranked { gate, .. } => gate,
            _ => None,
        };
        std::iter::once(self.column).chain(tie)
    }

    pub fn label(&self) -> String {
        format!("{} {:?}", self.column, self.domain)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SurveyKind {
    Nearby,
    Overall,
    Census(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Survey {
    pub column: ColumnId,
    pub kind: SurveyKind,
}

impl Survey {
    pub fn label(&self) -> String {
        format!("{} {:?}", self.column, self.kind)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GiftKind {
    Word,
    Wide,
    Signed,
    Flag,
    Decimal,
}

impl GiftKind {
    pub fn limbs(self, words: u32) -> u32 {
        match self {
            Self::Flag => 1,
            Self::Word | Self::Wide | Self::Signed => 2,
            Self::Decimal => 3 * words,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Settling {
    Sum(GiftKind),
    Most,
    Winner { claimant: &'static str },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Gift {
    pub column: ColumnId,
    pub settling: Settling,
}

impl Gift {
    pub fn label(&self) -> String {
        format!("{} {:?}", self.column, self.settling)
    }

    pub fn touch(&self) -> Touch {
        Touch {
            column: self.column,
            reach: Reach::Any,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyCount {
    Fixed(u32),
    Named(&'static str),
}

impl From<u32> for KeyCount {
    fn from(count: u32) -> Self {
        Self::Fixed(count)
    }
}

pub trait Fault: 'static {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FaultId {
    name: &'static str,
}

impl FaultId {
    pub fn of<F: Fault>() -> Self {
        Self {
            name: type_name::<F>(),
        }
    }

    pub fn name(self) -> &'static str {
        self.name
            .rsplit_once("::")
            .map_or(self.name, |(_, name)| name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    Own,
    Any,
}

impl Reach {
    pub fn widened(self, other: Self) -> Self {
        match (self, other) {
            (Self::Own, Self::Own) => Self::Own,
            _ => Self::Any,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AccessScope {
    #[default]
    Listed,
    Reads,
    Everything,
}

impl AccessScope {
    pub fn loose(self, tables: Vec<&'static str>) -> Vec<&'static str> {
        match self {
            Self::Everything => tables,
            Self::Listed | Self::Reads => Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grasp {
    Shared,
    Mutable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Typed,
    Own,
    Raw,
}

impl View {
    pub fn scope(self, grasp: Grasp) -> AccessScope {
        match (self, grasp) {
            (Self::Typed | Self::Own, _) => AccessScope::Listed,
            (Self::Raw, Grasp::Shared) => AccessScope::Reads,
            (Self::Raw, Grasp::Mutable) => AccessScope::Everything,
        }
    }

    pub fn bundled(self) -> Self {
        match self {
            Self::Raw => Self::Raw,
            Self::Typed | Self::Own => Self::Own,
        }
    }

    pub fn untraced(self, grasp: Grasp) -> AccessScope {
        match (self, grasp) {
            (Self::Own | Self::Raw, Grasp::Shared) => AccessScope::Reads,
            (Self::Typed, _) | (_, Grasp::Mutable) => AccessScope::Everything,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Touch {
    pub column: ColumnId,
    pub reach: Reach,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gathering {
    ByKey(&'static str),
    Running,
    Columns(usize),
    List { words: usize },
    Many { words: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TallyId {
    pub name: &'static str,
    pub gathering: Gathering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TallyUse {
    Posts(TallyId),
    Reads(TallyId),
}

impl TallyUse {
    pub fn posted(self) -> Option<TallyId> {
        match self {
            Self::Posts(id) => Some(id),
            Self::Reads(_) => None,
        }
    }

    pub fn read(self) -> Option<TallyId> {
        match self {
            Self::Posts(_) => None,
            Self::Reads(id) => Some(id),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FilterTouch {
    pub name: &'static str,
    pub table: &'static str,
    pub reads: Vec<Touch>,
    pub plan: Arc<dyn Any + Send + Sync>,
}
