use std::{
    any::{Any, type_name},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColumnId {
    pub table: &'static str,
    pub name: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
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
    pub fn label(&self) -> String {
        format!(
            "{}::{} {:?}",
            self.column.table, self.column.name, self.domain
        )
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AccessScope {
    #[default]
    Listed,
    Reads,
    Everything,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grasp {
    Shared,
    Mutable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Typed,
    Raw,
}

impl View {
    pub fn scope(self, grasp: Grasp) -> AccessScope {
        match (self, grasp) {
            (Self::Typed, _) => AccessScope::Listed,
            (Self::Raw, Grasp::Shared) => AccessScope::Reads,
            (Self::Raw, Grasp::Mutable) => AccessScope::Everything,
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
