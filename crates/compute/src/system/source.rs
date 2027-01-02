use crate::kernel::Scope;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct SourceWork {
    pub operations: usize,
    pub global_loads: usize,
    pub global_stores: usize,
    pub blocks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FunctionInfo {
    pub name: &'static str,
    pub result: &'static str,
    pub blocks: usize,
    pub definitions: usize,
    pub merges: usize,
    pub uses: usize,
    pub peak_live: usize,
    pub peak_words: usize,
    pub optimizations: &'static [&'static str],
    pub escapes: usize,
    pub aliases: usize,
    pub calls: &'static [&'static str],
    pub resolved: &'static [&'static str],
    pub conflicts: &'static [&'static str],
    pub ranges: &'static [&'static str],
    pub effects: &'static [&'static str],
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub collections: &'static [&'static str],
    pub boundaries: &'static [&'static str],
}

impl FunctionInfo {
    pub(super) fn expanded(mut self) -> Self {
        if let Some((module, function)) = self.name.rsplit_once("::")
            && module.rsplit("::").next() == Some(function)
        {
            self.name = module;
        }
        self
    }

    pub fn requires_turn(&self) -> bool {
        self.effects.iter().any(|effect| {
            matches!(
                *effect,
                "random" | "clock" | "transaction" | "event" | "lifecycle"
            )
        })
    }
}

impl std::fmt::Display for FunctionInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} -> {}, {} blocks, {} SSA values, {} merges, {} uses, {} peak live, {} estimated live words, {} escaping, {} possible aliases",
            self.name,
            self.result,
            self.blocks,
            self.definitions,
            self.merges,
            self.uses,
            self.peak_live,
            self.peak_words,
            self.escapes,
            self.aliases
        )?;
        for (label, items) in [
            ("optimizations", self.optimizations),
            ("effects", self.effects),
            ("calls", self.calls),
            ("resolved", self.resolved),
            ("possible aliases", self.conflicts),
            ("bounds", self.ranges),
            ("reads", self.inputs),
            ("writes", self.outputs),
            ("collections", self.collections),
            ("conservative", self.boundaries),
        ] {
            if !items.is_empty() {
                write!(f, ", {label} [{}]", items.join(", "))?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RuleSource {
    pub name: &'static str,
    pub definition: &'static str,
    pub lines: BTreeMap<String, SourceWork>,
    pub local_array_words: usize,
    pub peak_value_words: usize,
    pub peak_location: Option<String>,
    pub live_origins: BTreeMap<String, usize>,
    pub functions: Vec<FunctionInfo>,
    pub reads: Vec<String>,
    pub writes: Vec<String>,
}

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl RuleSource {
    pub fn enable() {
        ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn enabled() -> bool {
        ENABLED.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn compiler_counts() -> BTreeMap<&'static str, usize> {
        crate::runtime::compiler_counts()
    }

    pub(super) fn trace(
        scope: &Scope,
        spec: &super::SystemSpec,
        functions: &[FunctionInfo],
    ) -> Self {
        let mut summary = Self {
            name: spec.name,
            definition: spec.location,
            lines: BTreeMap::new(),
            local_array_words: 0,
            peak_value_words: 0,
            peak_location: None,
            live_origins: BTreeMap::new(),
            functions: functions.to_vec(),
            reads: Vec::new(),
            writes: Vec::new(),
        };
        summary.local_array_words = scope.private_words.get();
        summary.lines.insert(
            spec.location.to_string(),
            SourceWork {
                operations: scope.operations.get(),
                blocks: scope.blocks(),
                global_loads: scope.loads.get(),
                global_stores: scope.stores.get(),
            },
        );
        summary
    }
}
