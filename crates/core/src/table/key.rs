use super::{ColumnId, ColumnSchema, KeyCount, Unlisted, Width};
use bad_econ_compute::system::{StandIns, SystemParam, Unit};
use cubecl::prelude::*;
use std::{collections::BTreeSet, marker::PhantomData, sync::Arc};

pub trait Key: 'static {
    const COUNT: KeyCount;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NamedExtent {
    name: &'static str,
    count: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Extents {
    named: Arc<[NamedExtent]>,
    whole: Arc<BTreeSet<ColumnId>>,
    unlisted: Unlisted,
}

impl Extents {
    pub fn assumed() -> Self {
        Self {
            unlisted: Unlisted::Assumed,
            ..Self::default()
        }
    }

    pub fn with(&self, name: &'static str, count: u32) -> Self {
        Self {
            named: self
                .named
                .iter()
                .copied()
                .filter(|extent| extent.name != name)
                .chain([NamedExtent { name, count }])
                .collect(),
            ..self.clone()
        }
    }

    pub fn holding_whole(&self, columns: impl IntoIterator<Item = ColumnId>) -> Self {
        Self {
            whole: Arc::new(self.whole.iter().copied().chain(columns).collect()),
            ..self.clone()
        }
    }

    pub fn whole(&self) -> &BTreeSet<ColumnId> {
        &self.whole
    }

    pub(super) fn width(&self, column: &ColumnSchema) -> Width {
        match self.whole.contains(&column.id) {
            true => Width::Whole,
            false => column.width,
        }
    }

    pub fn count(&self, key: KeyCount) -> u32 {
        match key {
            KeyCount::Fixed(count) => count,
            KeyCount::Named(name) => {
                let listed = self.named.iter().find(|extent| extent.name == name);
                match (listed, self.unlisted) {
                    (Some(extent), _) => extent.count,
                    (None, Unlisted::Assumed) => 1,
                    (None, Unlisted::Refused) => {
                        panic!("the world declares no extent named {name}")
                    }
                }
            }
        }
    }
}

#[derive(CubeType)]
pub struct At<K: 'static> {
    index: u32,
    #[cube(comptime)]
    key: PhantomData<K>,
}

super::phantom_copy!(At, AtExpand);

#[cube]
impl<K: 'static> At<K> {
    pub fn new(index: u32) -> At<K> {
        At::<K> {
            index,
            key: comptime!(PhantomData),
        }
    }

    pub fn index(&self) -> u32 {
        self.index
    }
}

impl<K: 'static> SystemParam for At<K> {
    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> AtExpand<K> {
        At::<K>::__expand_new(unit.scope, unit.place().key)
    }
}
