use super::{ColumnId, ConfigId, StandIn, StandIns, SystemParam, Unit, config::CONFIG_LABEL};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId {
    pub name: &'static str,
}

impl fmt::Display for ResourceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name)
    }
}

pub trait Resource: LaunchArg {
    const NAME: &'static str;
    const BINDINGS: usize = 1;
    const COLUMNS: &'static [ColumnId] = &[];

    fn standing() -> Option<Self::CompilationArg> {
        None
    }
}

fn stand_ins<T: Resource>() -> StandIns {
    T::standing().map_or(StandIns::Unknown, |standing| {
        StandIns::Known(vec![StandIn::new::<T>(CONFIG_LABEL, standing)])
    })
}

pub trait Constant: LaunchArg {}

pub trait Transient: Resource {
    fn bind(buffer: &CubeTensor) -> Self::RuntimeArg;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharing {
    Read,
    Write,
    Commute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overlap {
    Compatible,
    Exclusive,
}

impl Sharing {
    pub fn joined(self, other: Self) -> Self {
        match (self, other) {
            (Self::Read, Self::Read) => Self::Read,
            (Self::Commute, Self::Commute) => Self::Commute,
            _ => Self::Write,
        }
    }

    pub fn with(self, other: Self) -> Overlap {
        match (self, other) {
            (Self::Read, Self::Read) | (Self::Commute, Self::Commute) => Overlap::Compatible,
            _ => Overlap::Exclusive,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceTouch {
    pub id: ResourceId,
    pub source: Option<ConfigId>,
    pub sharing: Sharing,
    pub bindings: usize,
    pub columns: &'static [ColumnId],
}

impl ResourceTouch {
    pub fn of<T: Resource>(sharing: Sharing) -> Self {
        Self {
            id: ResourceId { name: T::NAME },
            source: Some(ConfigId::of::<T>()),
            sharing,
            bindings: T::BINDINGS,
            columns: T::COLUMNS,
        }
    }

    pub fn standing(name: &'static str, sharing: Sharing) -> Self {
        Self {
            id: ResourceId { name },
            source: None,
            sharing,
            bindings: 0,
            columns: &[],
        }
    }

    pub fn written(&self) -> &'static [ColumnId] {
        match self.sharing {
            Sharing::Read => &[],
            Sharing::Write | Sharing::Commute => self.columns,
        }
    }
}

#[derive(CubeType)]
pub struct Res<T: Resource> {
    value: T,
}

#[cube]
impl<T: Resource> Res<T> {
    pub fn get(&self) -> &T {
        &self.value
    }
}

impl<T: Resource> SystemParam for Res<T> {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch::of::<T>(Sharing::Read)]
    }

    fn stand_ins() -> StandIns {
        stand_ins::<T>()
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        ResExpand {
            value: unit.arguments.read::<T>(CONFIG_LABEL).clone_unchecked(),
        }
    }
}

#[derive(CubeType)]
pub struct ResMut<T: Resource> {
    pub value: T,
}

impl<T: Resource> SystemParam for ResMut<T> {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch::of::<T>(Sharing::Write)]
    }

    fn stand_ins() -> StandIns {
        stand_ins::<T>()
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        ResMutExpand {
            value: unit.arguments.read::<T>(CONFIG_LABEL).clone_unchecked(),
        }
    }
}
