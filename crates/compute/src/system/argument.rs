use super::frame::ScalarCount;
use crate::kernel::prelude::*;
use crate::{
    Device,
    memo::Memo,
    storage::tiles::{Words, WordsExpand},
};
use std::{
    any::{Any, type_name},
    cell::{Ref, RefCell, RefMut},
    collections::HashSet,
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

#[derive(Default)]
struct QuickHasher(u64);

pub(super) fn digest(value: &impl Hash) -> u64 {
    let mut state = QuickHasher::default();
    value.hash(&mut state);
    state.finish()
}

impl Hasher for QuickHasher {
    fn write(&mut self, bytes: &[u8]) {
        bytes.chunks(size_of::<u64>()).for_each(|chunk| {
            let mut word = [0; size_of::<u64>()];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        });
    }

    fn write_u32(&mut self, word: u32) {
        self.write_u64(u64::from(word));
    }

    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_usize(&mut self, word: usize) {
        self.write_u64(word as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct SharedSlots(u32);

impl SharedSlots {
    pub fn insert(&mut self, buffer: usize) {
        self.0 |= 1 << buffer;
    }

    pub fn joined(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    fn holds(self, buffer: usize) -> bool {
        self.0 >> buffer & 1 == 1
    }
}

pub(super) struct Frame {
    table: WordsExpand,
    row: NativeExpand<u32>,
    shared: RefCell<HashSet<usize>>,
}

#[device_fn]
fn frame_row(first: u32, part: u32, #[comptime] stride: u32) -> u32 {
    first + part * stride
}

#[device_fn]
fn frame_word(table: &Words, row: u32, #[comptime] word: u32) -> u32 {
    table.get(row + word)
}

#[device_fn]
fn frame_decimal(table: &Words, row: u32, #[comptime] word: u32) -> f32 {
    f32::reinterpret(table.get(row + word))
}

impl Frame {
    pub fn new(
        scope: &Scope,
        table: WordsExpand,
        first: NativeExpand<u32>,
        part: NativeExpand<u32>,
        stride: u32,
    ) -> Self {
        Self {
            row: frame_row::expand(scope, first, part, stride),
            table,
            shared: RefCell::default(),
        }
    }

    pub fn writes_shared(&self, scope: &Scope) -> bool {
        let shared = self.shared.borrow();
        shared.iter().any(|&id| scope.written(id))
    }

    fn word(&self, scope: &Scope, word: usize) -> NativeExpand<u32> {
        frame_word::expand(scope, &self.table, self.row, word as u32)
    }

    fn index(&self, scope: &Scope, word: usize) -> NativeExpand<usize> {
        usize::__expand_cast_from(scope, self.word(scope, word))
    }

    fn decimal(&self, scope: &Scope, word: usize) -> NativeExpand<f32> {
        frame_decimal::expand(scope, &self.table, self.row, word as u32)
    }

    fn laid_out(&self, scope: &Scope, shape: FrameShape) -> InputRow {
        let decimals = shape.start + shape.scalars.words;
        InputRow {
            words: (shape.start..decimals)
                .map(|word| self.word(scope, word))
                .collect(),
            decimals: (decimals..decimals + shape.scalars.decimals)
                .map(|word| self.decimal(scope, word))
                .collect(),
            windows: (0..shape.buffers)
                .map(|buffer| shape.start + shape.scalars.all() + 2 * buffer)
                .map(|word| Window {
                    start: self.index(scope, word),
                    length: self.index(scope, word + 1),
                })
                .collect(),
        }
    }
}

trait ErasedArgument: fmt::Debug + Send + Sync {
    fn expand(&self, builder: &mut KernelBuilder, frame: Option<&Frame>) -> Box<dyn Any>;
    fn matches(&self, other: &dyn ErasedArgument) -> bool;
    fn digest(&self, state: &mut dyn Hasher);
    fn value(&self) -> &dyn Any;
    fn buffers(&self) -> usize;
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
    fn expand(&self, builder: &mut KernelBuilder, _frame: Option<&Frame>) -> Box<dyn Any> {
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

    fn buffers(&self) -> usize {
        static COUNTS: Memo<u64, usize> = Memo::new();
        let mut state = QuickHasher::default();
        type_name::<P>().hash(&mut state);
        self.argument.hash(&mut state);
        *COUNTS.get(state.finish(), || {
            let mut builder = KernelBuilder::default();
            P::expand(&self.argument, &mut builder);
            builder.buffers
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct FrameShape {
    pub start: usize,
    pub scalars: ScalarCount,
    pub buffers: usize,
    pub shared: SharedSlots,
}

impl FrameShape {
    pub fn end(self) -> usize {
        self.start + self.scalars.all() + 2 * self.buffers
    }
}

#[derive(Debug)]
struct Framed {
    argument: Arc<dyn ErasedArgument>,
    shape: FrameShape,
}

impl ErasedArgument for Framed {
    fn expand(&self, builder: &mut KernelBuilder, frame: Option<&Frame>) -> Box<dyn Any> {
        let frame = frame.expect("an instanced argument needs a frame");
        let row = frame.laid_out(&builder.scope, self.shape);
        let first = builder.buffers;
        frame.shared.borrow_mut().extend(
            (0..self.shape.buffers)
                .filter(|&slot| self.shape.shared.holds(slot))
                .map(|slot| first + slot),
        );
        builder.row = Some(row);
        let expanded = self.argument.expand(builder, None);
        let row = builder.row.take().unwrap();
        assert!(row.words.is_empty() && row.decimals.is_empty() && row.windows.is_empty());
        expanded
    }

    fn matches(&self, other: &dyn ErasedArgument) -> bool {
        other.value().downcast_ref::<Self>().is_some_and(|other| {
            self.shape == other.shape && self.argument.matches(other.argument.as_ref())
        })
    }

    fn digest(&self, mut state: &mut dyn Hasher) {
        self.shape.hash(&mut state);
        self.argument.digest(state);
    }

    fn value(&self) -> &dyn Any {
        self
    }

    fn buffers(&self) -> usize {
        self.shape.buffers
    }
}

type Register = dyn FnOnce(&mut KernelLauncher) -> Arc<dyn ErasedArgument> + Send + Sync;

const RESERVED_BUFFERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Need {
    Required,
    WithinBuffers(usize),
}

pub struct BoundArgument {
    key: ArgumentKey,
    need: Need,
    register: Box<Register>,
}

impl BoundArgument {
    pub fn new<P: LaunchArg>(label: &str, argument: P::RuntimeArg) -> Self
    where
        P::RuntimeArg: 'static,
    {
        Self {
            key: ArgumentKey::of::<P>(label),
            need: Need::Required,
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

    pub fn spare(self, device: &Device) -> Self {
        let most = device.client.properties().hardware.max_bindings as usize;
        Self {
            need: Need::WithinBuffers(most.saturating_sub(RESERVED_BUFFERS)),
            ..self
        }
    }

    pub(super) fn fitted(
        self,
        held: &[CompiledArgument],
        launcher: &mut KernelLauncher,
    ) -> Option<CompiledArgument> {
        let fits = match self.need {
            Need::Required => true,
            Need::WithinBuffers(most) => {
                held.iter().map(CompiledArgument::buffers).sum::<usize>() < most
            }
        };
        fits.then(|| self.register(launcher))
    }

    pub(super) fn register(self, launcher: &mut KernelLauncher) -> CompiledArgument {
        CompiledArgument {
            key: self.key,
            argument: (self.register)(launcher),
        }
    }

    pub(super) fn compiled(self) -> CompiledArgument {
        let mut launcher = KernelLauncher::acquire();
        let compiled = self.register(&mut launcher);
        launcher.recycle();
        compiled
    }

    pub fn stand_in(self) -> StandIn {
        StandIn::of(self.compiled())
    }
}

#[derive(Clone, Debug)]
pub(super) struct CompiledArgument {
    key: ArgumentKey,
    argument: Arc<dyn ErasedArgument>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandIn {
    compiled: CompiledArgument,
    digest: u64,
}

impl Hash for StandIn {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.digest.hash(state);
    }
}

impl StandIn {
    pub fn supplied(&self) -> bool {
        self.label() == super::CONFIG_LABEL
    }

    pub fn is<P: 'static>(&self) -> bool {
        self.key().kind == type_name::<P>()
    }

    fn of(compiled: CompiledArgument) -> Self {
        Self {
            digest: digest(&compiled),
            compiled,
        }
    }

    pub fn new<P: LaunchArg>(label: &str, argument: P::CompilationArg) -> Self {
        Self::of(CompiledArgument {
            key: ArgumentKey::of::<P>(label),
            argument: Arc::new(Registered::<P> { argument }),
        })
    }

    pub(super) fn key(&self) -> &ArgumentKey {
        &self.compiled.key
    }

    pub(super) fn label(&self) -> &str {
        &self.compiled.key.label
    }
}

impl CompiledArgument {
    pub fn buffers(&self) -> usize {
        self.argument.buffers()
    }

    pub fn bound(
        &self,
        register: impl FnOnce(&mut KernelLauncher) + Send + Sync + 'static,
    ) -> BoundArgument {
        self.registered(self.argument.clone(), register)
    }

    pub fn framed(
        &self,
        shape: FrameShape,
        register: impl FnOnce(&mut KernelLauncher) + Send + Sync + 'static,
    ) -> BoundArgument {
        let argument = self.argument.clone();
        self.registered(Arc::new(Framed { argument, shape }), register)
    }

    fn registered(
        &self,
        argument: Arc<dyn ErasedArgument>,
        register: impl FnOnce(&mut KernelLauncher) + Send + Sync + 'static,
    ) -> BoundArgument {
        BoundArgument {
            key: self.key.clone(),
            need: Need::Required,
            register: Box::new(move |launcher| {
                register(launcher);
                argument
            }),
        }
    }
}

impl PartialEq for CompiledArgument {
    fn eq(&self, other: &Self) -> bool {
        let same = Arc::ptr_eq(&self.argument, &other.argument);
        self.key == other.key && (same || self.argument.matches(other.argument.as_ref()))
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
    pub(super) fn expand(
        compiled: &[CompiledArgument],
        builder: &mut KernelBuilder,
        frame: Option<&Frame>,
    ) -> Self {
        Self {
            values: compiled
                .iter()
                .map(|compiled| ExpandedArgument {
                    key: compiled.key.clone(),
                    value: compiled.argument.expand(builder, frame),
                })
                .collect(),
        }
    }

    pub(super) fn standing(stand_ins: &[StandIn], builder: &mut KernelBuilder) -> Self {
        let compiled = stand_ins
            .iter()
            .map(|stand_in| stand_in.compiled.clone())
            .collect::<Vec<_>>();
        Self::expand(&compiled, builder, None)
    }

    fn held<P: LaunchArg>(&self, key: &ArgumentKey) -> Option<&RefCell<P::ExpandType>> {
        self.values
            .iter()
            .find(|argument| argument.key == *key)
            .and_then(|argument| argument.value.downcast_ref())
    }

    pub fn holds(&self, label: &str) -> bool {
        self.values
            .iter()
            .any(|argument| argument.key.label.as_ref() == label)
    }

    fn cell<P: LaunchArg>(&self, label: &str) -> &RefCell<P::ExpandType> {
        let key = ArgumentKey::of::<P>(label);
        self.held::<P>(&key)
            .unwrap_or_else(|| panic!("the stage does not bind {key:?}"))
    }

    pub fn find<P: LaunchArg>(&self, label: &str) -> Option<Ref<'_, P::ExpandType>> {
        self.held::<P>(&ArgumentKey::of::<P>(label))
            .map(RefCell::borrow)
    }

    pub fn read<P: LaunchArg>(&self, label: &str) -> Ref<'_, P::ExpandType> {
        self.cell::<P>(label).borrow()
    }

    pub fn write<P: LaunchArg>(&self, label: &str) -> RefMut<'_, P::ExpandType> {
        self.cell::<P>(label).borrow_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{system::AsBufferArg, testing::device};
    use anyhow::Result;

    #[test]
    fn a_spare_argument_is_left_out_when_no_buffer_is_free_on_gpu() -> Result<()> {
        let device = device(64)?;
        let words = device.tensor(&[0]);
        let bound = |label: &str| BoundArgument::new::<Words>(label, words.buffer_arg());
        let kept = |most: usize| {
            let mut launcher = KernelLauncher::default();
            let held = ["first", "second"].map(|label| bound(label).register(&mut launcher));
            let spare = BoundArgument {
                need: Need::WithinBuffers(most),
                ..bound("spare")
            };
            spare.fitted(&held, &mut launcher).is_some()
        };
        assert_eq!([2, 3].map(kept), [false, true]);
        Ok(())
    }
}
