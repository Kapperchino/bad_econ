use cubecl::prelude::*;
use std::{
    any::{Any, type_name},
    cell::{Ref, RefCell, RefMut},
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArgumentKey {
    kind: &'static str,
    label: Arc<str>,
}

impl ArgumentKey {
    pub fn of<P: 'static>(label: &str) -> Self {
        Self {
            kind: type_name::<P>(),
            label: label.into(),
        }
    }
}

trait ErasedArgument: fmt::Debug + Send + Sync {
    fn expand(&self, builder: &mut KernelBuilder) -> Box<dyn Any>;
    fn matches(&self, other: &dyn ErasedArgument) -> bool;
    fn digest(&self, state: &mut dyn Hasher);
    fn value(&self) -> &dyn Any;
}

struct Registered<P: LaunchArg> {
    argument: P::CompilationArg,
}

impl<P: LaunchArg> fmt::Debug for Registered<P> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.argument.fmt(formatter)
    }
}

impl<P: LaunchArg> ErasedArgument for Registered<P> {
    fn expand(&self, builder: &mut KernelBuilder) -> Box<dyn Any> {
        Box::new(RefCell::new(P::expand(&self.argument, builder)))
    }

    fn matches(&self, other: &dyn ErasedArgument) -> bool {
        other
            .value()
            .downcast_ref::<P::CompilationArg>()
            .is_some_and(|other| *other == self.argument)
    }

    fn digest(&self, mut state: &mut dyn Hasher) {
        self.argument.hash(&mut state);
    }

    fn value(&self) -> &dyn Any {
        &self.argument
    }
}

type Register = dyn FnOnce(&mut KernelLauncher) -> Arc<dyn ErasedArgument> + Send + Sync;

pub struct BoundArgument {
    key: ArgumentKey,
    register: Box<Register>,
}

impl BoundArgument {
    pub fn new<P: LaunchArg>(label: &str, argument: P::RuntimeArg) -> Self
    where
        P::RuntimeArg: 'static,
    {
        Self {
            key: ArgumentKey::of::<P>(label),
            register: Box::new(move |launcher| {
                Arc::new(Registered::<P> {
                    argument: P::register(argument, launcher),
                })
            }),
        }
    }

    pub fn key(&self) -> &ArgumentKey {
        &self.key
    }

    pub(super) fn register(self, launcher: &mut KernelLauncher) -> CompiledArgument {
        CompiledArgument {
            key: self.key,
            argument: (self.register)(launcher),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct CompiledArgument {
    key: ArgumentKey,
    argument: Arc<dyn ErasedArgument>,
}

impl PartialEq for CompiledArgument {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.argument.matches(other.argument.as_ref())
    }
}

impl Eq for CompiledArgument {}

impl Hash for CompiledArgument {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.hash(state);
        self.argument.digest(state);
    }
}

struct ExpandedArgument {
    key: ArgumentKey,
    value: Box<dyn Any>,
}

pub struct Arguments {
    values: Vec<ExpandedArgument>,
}

impl Arguments {
    pub(super) fn expand(compiled: &[CompiledArgument], builder: &mut KernelBuilder) -> Self {
        Self {
            values: compiled
                .iter()
                .map(|compiled| ExpandedArgument {
                    key: compiled.key.clone(),
                    value: compiled.argument.expand(builder),
                })
                .collect(),
        }
    }

    fn cell<P: LaunchArg>(&self, label: &str) -> &RefCell<P::ExpandType> {
        let key = ArgumentKey::of::<P>(label);
        self.values
            .iter()
            .find(|argument| argument.key == key)
            .and_then(|argument| argument.value.downcast_ref())
            .unwrap_or_else(|| panic!("the stage does not bind {key:?}"))
    }

    pub fn read<P: LaunchArg>(&self, label: &str) -> Ref<'_, P::ExpandType> {
        self.cell::<P>(label).borrow()
    }

    pub fn write<P: LaunchArg>(&self, label: &str) -> RefMut<'_, P::ExpandType> {
        self.cell::<P>(label).borrow_mut()
    }
}
