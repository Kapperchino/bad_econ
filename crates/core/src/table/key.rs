use cubecl::prelude::*;
use std::{marker::PhantomData, sync::Arc};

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
}

impl Extents {
    pub fn with(&self, name: &'static str, count: u32) -> Self {
        Self {
            named: self
                .named
                .iter()
                .copied()
                .filter(|extent| extent.name != name)
                .chain([NamedExtent { name, count }])
                .collect(),
        }
    }

    pub fn count(&self, key: KeyCount) -> u32 {
        match key {
            KeyCount::Fixed(count) => count,
            KeyCount::Named(name) => self
                .named
                .iter()
                .find(|extent| extent.name == name)
                .map(|extent| extent.count)
                .unwrap_or_else(|| panic!("the world declares no extent named {name}")),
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
