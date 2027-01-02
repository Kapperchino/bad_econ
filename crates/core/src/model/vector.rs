use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    system::{ResourceTouch, Sharing, StandIn, StandIns, SystemParam, Unit},
    table::{Column, TableName},
    world::{Scratch, World},
};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::{
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Cardinality, Temporary},
};
use std::marker::PhantomData;

#[derive(KernelType, KernelArgs, Clone)]
#[expand(derive(Clone))]
pub struct Storage {
    words: Words,
    capacity: u32,
    stride: u32,
}

pub trait Layout: 'static {
    const OWNERS: Option<&'static str>;
    const CARDINALITY: Cardinality = Cardinality::Rows;
}

pub struct PerRow<T>(PhantomData<T>);

impl<T: TableName> Layout for PerRow<T> {
    const OWNERS: Option<&'static str> = Some(T::NAME);
}

macro_rules! joined {
    ($($kind:ident),*) => {$(
        pub struct $kind<O,S>(PhantomData<(O,S)>);

        impl<O: TableName,S: TableName> Layout for $kind<O,S> {
            const OWNERS: Option<&'static str> = Some(O::NAME);
            const CARDINALITY: Cardinality = Cardinality::$kind(S::NAME);
        }
    )*};
}

joined!(Pairs, Outer, Chain);

pub struct Partitioned;

impl Layout for Partitioned {
    const OWNERS: Option<&'static str> = None;
}

#[derive(KernelType)]
pub struct Space<S: 'static, O: 'static, T: 'static, K: 'static> {
    storage: Storage,
    #[fixed]
    marker: PhantomData<(S, O, T, K)>,
}

impl<S: TableName, O: Layout, T: Column, K: 'static> SystemParam for Space<S, O, T, K> {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch {
            bindings: 1,
            ..ResourceTouch::standing(std::any::type_name::<Self>(), Sharing::Write)
        }]
    }

    fn temporaries() -> Vec<Temporary> {
        vec![Temporary {
            name: std::any::type_name::<Self>(),
            source: S::NAME,
            owners: O::OWNERS,
            cardinality: O::CARDINALITY,
            width: T::WORDS,
        }]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<Storage>(
            std::any::type_name::<Self>(),
            StorageCompilationArg {
                words: Words::standing(),
                capacity: Default::default(),
                stride: Default::default(),
            },
        )])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        SpaceExpand {
            storage: unit
                .arguments
                .read::<Storage>(std::any::type_name::<Self>())
                .clone(),
            marker: PhantomData,
        }
    }
}

pub(crate) fn bind(world: &World, space: &Temporary, slot: usize) -> BoundArgument {
    let source = world.table(space.source);
    let owners = space.owners.map_or(1, |name| world.table(name).rows);
    let rows = source.rows;
    let stride = match space.cardinality {
        Cardinality::Rows => Some(rows),
        Cardinality::Pairs(name) => rows.checked_mul(world.table(name).rows),
        Cardinality::Chain(name) => rows.checked_add(world.table(name).rows),
        Cardinality::Outer(name) => {
            let other = world.table(name).rows;
            rows.checked_mul(other)
                .and_then(|pairs| pairs.checked_add(rows))
                .and_then(|n| n.checked_add(other))
        }
    }
    .unwrap_or_default();
    let words = stride
        .checked_mul(owners)
        .and_then(|items| items.checked_mul(space.width))
        .filter(|&words| words <= u32::MAX as usize)
        .filter(|&words| {
            (words as u64) * 4
                <= world
                    .device
                    .memory_budget
                    .bytes()
                    .min(world.device.client.properties().memory.max_page_size)
        })
        .unwrap_or_default();
    let buffer = source
        .derived
        .scratch(&world.device, Scratch::Temporary(slot), words.max(1));
    BoundArgument::new::<Storage>(
        space.name,
        StorageLaunch {
            words: buffer.buffer_arg(),
            capacity: (words / space.width) as u32,
            stride: stride as u32,
        },
    )
}

#[derive(KernelType)]
pub struct Values<T: Column> {
    storage: Storage,
    start: u32,
    used: u32,
    #[fixed]
    marker: PhantomData<T>,
}

#[device_fn]
impl<S: 'static, O: 'static, T: Column, K: 'static> Space<S, O, T, K> {
    pub fn for_row(&self, row: u32) -> Values<T> {
        self.at(row * self.storage.stride)
    }

    pub fn at(&self, start: u32) -> Values<T> {
        Values::<T> {
            storage: self.storage.clone(),
            start,
            used: 0u32,
            marker: comptime!(PhantomData),
        }
    }
}

#[device_fn]
impl<T: Column> Values<T> {
    pub fn count(&self) -> u32 {
        self.used
    }

    pub fn at(&self, index: u32) -> T {
        let at = (self.start + index) * comptime!(T::WORDS as u32);
        T::load(&self.storage.words, at)
    }

    pub fn push(&mut self, value: T, faults: &mut Faults) {
        let slot = self.start + self.used;
        let fits = slot < self.storage.capacity;
        faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), !fits);
        if fits {
            T::store(
                &mut self.storage.words,
                slot * comptime!(T::WORDS as u32),
                value,
            );
            self.used += 1;
        }
    }
}
