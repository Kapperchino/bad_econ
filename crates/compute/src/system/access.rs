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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Touch {
    pub column: ColumnId,
    pub reach: Reach,
}

#[derive(Clone, Debug)]
pub struct FilterTouch {
    pub name: &'static str,
    pub table: &'static str,
    pub reads: Vec<Touch>,
    pub plan: Arc<dyn Any + Send + Sync>,
}
