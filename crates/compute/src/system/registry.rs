use super::{System, SystemSpec};
use linkme::distributed_slice;
use std::{any::TypeId, collections::BTreeMap, sync::Arc};

pub struct Registered {
    pub module: &'static str,
    pub kind: fn() -> TypeId,
    pub spec: fn() -> Arc<SystemSpec>,
}

impl Registered {
    pub const fn of<S: System + Default>(module: &'static str) -> Self {
        Self {
            module,
            kind: TypeId::of::<S>,
            spec: || SystemSpec::shared(&S::default()),
        }
    }

    fn lies_in(&self, module: &str) -> bool {
        self.module
            .strip_prefix(module)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
    }
}

#[distributed_slice]
pub static SYSTEMS: [Registered];

#[derive(Clone, Debug, Default)]
pub struct SystemSet {
    systems: BTreeMap<TypeId, Arc<SystemSpec>>,
}

impl SystemSet {
    pub fn within(module: &str) -> Self {
        Self {
            systems: SYSTEMS
                .iter()
                .filter(|system| system.lies_in(module))
                .map(|system| ((system.kind)(), (system.spec)()))
                .collect(),
        }
    }

    pub fn of<S: System>(system: S) -> Self {
        Self::default().and(system)
    }

    pub fn and<S: System>(mut self, system: S) -> Self {
        self.systems
            .insert(TypeId::of::<S>(), SystemSpec::shared(&system));
        self
    }

    pub fn without<S: System>(mut self, _system: S) -> Self {
        self.systems.remove(&TypeId::of::<S>());
        self
    }

    pub fn joined(mut self, other: Self) -> Self {
        self.systems.extend(other.systems);
        self
    }

    pub fn specs(&self) -> impl Iterator<Item = &SystemSpec> {
        self.systems.values().map(Arc::as_ref)
    }

    pub fn contains(&self, kind: TypeId) -> bool {
        self.systems.contains_key(&kind)
    }
}
