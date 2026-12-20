use super::{Extent, SystemSpec};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StreamBinding {
    pub record: &'static str,
    pub label: Arc<str>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StreamBindings {
    pub input: Option<StreamBinding>,
    pub emitted: Vec<StreamBinding>,
    pub looked: Vec<StreamBinding>,
}

impl StreamBindings {
    pub(super) fn named(spec: &SystemSpec) -> Self {
        let binding = |record: &'static str| StreamBinding {
            record,
            label: record.into(),
        };
        Self {
            input: match spec.extent {
                Extent::Records { record } => Some(binding(record)),
                Extent::Rows { .. } | Extent::Listed { .. } | Extent::Dispatched => None,
            },
            emitted: spec.emits.iter().copied().map(binding).collect(),
            looked: spec.looks.iter().copied().map(binding).collect(),
        }
    }

    pub fn input(&self) -> &str {
        self.input
            .as_ref()
            .map(|binding| binding.label.as_ref())
            .expect("the system reads no stream")
    }

    fn labelled<'a>(bindings: &'a [StreamBinding], record: &str) -> Option<&'a str> {
        bindings
            .iter()
            .find(|binding| binding.record == record)
            .map(|binding| binding.label.as_ref())
    }

    pub fn emitted(&self, record: &str) -> &str {
        Self::labelled(&self.emitted, record)
            .unwrap_or_else(|| panic!("the system emits no {record}"))
    }

    pub fn looked(&self, record: &str) -> &str {
        Self::labelled(&self.looked, record)
            .unwrap_or_else(|| panic!("no joined stream holds {record}"))
    }
}
