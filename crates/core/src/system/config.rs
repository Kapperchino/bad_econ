use super::{SystemParam, Unit};
use crate::kernel::ArgumentKey;
use cubecl::prelude::*;
use std::any::type_name;

const CONFIG_LABEL: &str = "config";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConfigId {
    name: &'static str,
}

impl ConfigId {
    pub fn of<C: 'static>() -> Self {
        Self {
            name: type_name::<C>(),
        }
    }

    pub fn argument<C: LaunchArg>(argument: C::RuntimeArg) -> crate::kernel::BoundArgument
    where
        C::RuntimeArg: 'static,
    {
        crate::kernel::BoundArgument::new::<C>(CONFIG_LABEL, argument)
    }

    pub fn key<C: 'static>() -> ArgumentKey {
        ArgumentKey::of::<C>(CONFIG_LABEL)
    }
}

#[derive(CubeType)]
pub struct Config<C: LaunchArg> {
    pub value: C,
}

impl<C: LaunchArg> SystemParam for Config<C> {
    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        ConfigExpand {
            value: unit.arguments().read::<C>(CONFIG_LABEL).clone_unchecked(),
        }
    }
}
