use super::{Arguments, MembersExpand, PartitioningExpand};
use cubecl::prelude::*;
use std::{
    any::{Any, type_name},
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

pub trait SystemBody: fmt::Debug + Eq + Hash + Send + Sync + 'static {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand);

    fn expand_whole(&self, _scope: &Scope, _arguments: &Arguments, _space: &PartitioningExpand) {
        panic!("{self:?} runs one thread at a time");
    }

    fn label(&self) -> &'static str {
        type_name::<Self>()
    }
}

trait ErasedSystem: fmt::Debug + Send + Sync {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand);
    fn expand_whole(&self, scope: &Scope, arguments: &Arguments, space: &PartitioningExpand);
    fn matches(&self, other: &dyn ErasedSystem) -> bool;
    fn digest(&self, state: &mut dyn Hasher);
    fn value(&self) -> &dyn Any;
    fn name(&self) -> &'static str;
    fn label(&self) -> &'static str;
}

impl<S: SystemBody> ErasedSystem for S {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        SystemBody::expand(self, scope, arguments, members);
    }

    fn expand_whole(&self, scope: &Scope, arguments: &Arguments, space: &PartitioningExpand) {
        SystemBody::expand_whole(self, scope, arguments, space);
    }

    fn matches(&self, other: &dyn ErasedSystem) -> bool {
        other.value().downcast_ref::<S>() == Some(self)
    }

    fn digest(&self, mut state: &mut dyn Hasher) {
        self.hash(&mut state);
    }

    fn value(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &'static str {
        type_name::<S>()
    }

    fn label(&self) -> &'static str {
        SystemBody::label(self)
    }
}

#[derive(Clone)]
pub struct SystemHandle {
    body: Arc<dyn ErasedSystem>,
}

impl SystemHandle {
    pub fn new(body: impl SystemBody) -> Self {
        Self {
            body: Arc::new(body),
        }
    }

    pub fn name(&self) -> &'static str {
        self.body.name()
    }

    pub fn label(&self) -> &'static str {
        self.body.label()
    }

    pub(super) fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        self.body.expand(scope, arguments, members);
    }

    pub(super) fn expand_whole(
        &self,
        scope: &Scope,
        arguments: &Arguments,
        space: &PartitioningExpand,
    ) {
        self.body.expand_whole(scope, arguments, space);
    }
}

impl fmt::Debug for SystemHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct(self.name())
            .field("body", &self.body)
            .finish()
    }
}

impl PartialEq for SystemHandle {
    fn eq(&self, other: &Self) -> bool {
        self.body.matches(other.body.as_ref())
    }
}

impl Eq for SystemHandle {}

impl Hash for SystemHandle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.name().hash(state);
        self.body.digest(state);
    }
}
