use super::{ArgumentKey, BoundArgument, StandIns, SystemParam, Unit};
use bad_econ_compute::kernel::prelude::*;
use std::{any::type_name, fmt};

pub const CONFIG_LABEL: &str = "config";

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

    pub fn argument<C: LaunchArg>(argument: C::RuntimeArg) -> BoundArgument
    where
        C::RuntimeArg: 'static,
    {
        BoundArgument::new::<C>(CONFIG_LABEL, argument)
    }

    pub fn key<C: 'static>() -> ArgumentKey {
        ArgumentKey::of::<C>(CONFIG_LABEL)
    }
}

impl fmt::Display for ConfigId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(
            self.name
                .rsplit_once("::")
                .map_or(self.name, |(_, name)| name),
        )
    }
}

#[derive(KernelType)]
pub struct Config<C: LaunchArg> {
    pub value: C,
}

impl<C: LaunchArg> SystemParam for Config<C> {
    fn configs() -> Vec<ConfigId> {
        vec![ConfigId::of::<C>()]
    }

    fn stand_ins() -> StandIns {
        StandIns::supplied(ConfigId::of::<C>())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        ConfigExpand {
            value: unit
                .arguments
                .read::<C>(CONFIG_LABEL)
                .capture(unit.scope, Capture::Alias),
        }
    }
}
