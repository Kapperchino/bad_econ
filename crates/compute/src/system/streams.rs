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
}

impl StreamBindings {
    pub fn input(&self) -> &str {
        self.input
            .as_ref()
            .map(|binding| binding.label.as_ref())
            .expect("the system reads no stream")
    }

    pub fn emitted(&self, record: &str) -> &str {
        self.emitted
            .iter()
            .find(|binding| binding.record == record)
            .map(|binding| binding.label.as_ref())
            .unwrap_or_else(|| panic!("the system emits no {record}"))
    }
}
