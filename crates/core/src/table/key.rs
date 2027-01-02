use super::{ColumnId, ColumnSchema, KeyCount, Unlisted, Width};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::system::{StandIns, SystemParam, Unit};
use std::{collections::BTreeSet, marker::PhantomData, sync::Arc};

pub trait Key: 'static {
    const COUNT: KeyCount;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeySet {
    #[default]
    Every,
    Only(u32),
    Except(u32),
}

fn listed(mask: u32, key: u32) -> bool {
    mask.checked_shr(key).is_some_and(|rest| rest & 1 == 1)
}

fn listed_below(mask: u32, key: u32) -> u32 {
    let below = 1u32.checked_shl(key).map_or(u32::MAX, |next| next - 1);
    (mask & below).count_ones()
}

impl KeySet {
    pub(super) fn inline_keys(self, extent: u32) -> u32 {
        match self {
            Self::Except(mask) if mask.trailing_ones() == mask.count_ones() => {
                mask.count_ones().min(extent)
            }
            _ => extent,
        }
    }

    pub fn holds(self, key: u32) -> bool {
        match self {
            Self::Every => true,
            Self::Only(mask) => listed(mask, key),
            Self::Except(mask) => !listed(mask, key),
        }
    }

    pub(super) fn slot(self, key: u32) -> u32 {
        match self {
            Self::Every => key,
            Self::Only(mask) => listed_below(mask, key),
            Self::Except(mask) => key - listed_below(mask, key),
        }
    }

    pub(super) fn rest(self) -> Option<Self> {
        match self {
            Self::Every => None,
            Self::Only(mask) => Some(Self::Except(mask)),
            Self::Except(mask) => Some(Self::Only(mask)),
        }
    }
}

pub trait Subset<K: Key>: 'static {
    const KEYS: KeySet;
}

#[device_fn]
fn below(#[comptime] mask: u32, key: u32) -> u32 {
    (comptime!(mask).runtime() & ((1u32 << key) - 1u32)).count_ones()
}

#[device_fn]
pub(super) fn holds_key(#[comptime] keys: KeySet, key: u32) -> bool {
    match comptime!(keys) {
        KeySet::Every => true.runtime(),
        KeySet::Only(mask) => (comptime!(mask).runtime() >> key) & 1u32 == 1u32,
        KeySet::Except(mask) => (comptime!(mask).runtime() >> key) & 1u32 == 0u32,
    }
}

#[device_fn]
pub(super) fn key_slot(#[comptime] keys: KeySet, key: u32) -> u32 {
    match comptime!(keys) {
        KeySet::Every => key,
        KeySet::Only(mask) => below(mask, key),
        KeySet::Except(mask) => key - below(mask, key),
    }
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

#[derive(KernelType)]
pub struct At<K: 'static> {
    index: u32,
    #[fixed]
    key: PhantomData<K>,
}

super::phantom_copy!(At, AtExpand);

#[device_fn]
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

impl bad_econ_compute::kernel::Symbol for KeySet {
    fn capture(
        &self,
        _: &bad_econ_compute::kernel::Scope,
        _: bad_econ_compute::kernel::Capture,
    ) -> Self {
        *self
    }
}
