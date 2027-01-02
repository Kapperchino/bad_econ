use super::{Element, KernelType, NativeExpand, Scope, Slice};
use crate::runtime::{Client, Grid, Handle, Properties};
use std::{fmt::Debug, hash::Hash};

pub trait LaunchArg: KernelType<ExpandType: 'static> + 'static {
    type RuntimeArg: Send + Sync + 'static;
    type CompilationArg: Debug + Hash + Eq + Clone + Send + Sync + 'static;
    fn register(input: Self::RuntimeArg, launcher: &mut KernelLauncher) -> Self::CompilationArg;
    fn expand(plan: &Self::CompilationArg, builder: &mut KernelBuilder) -> Self::ExpandType;
}

#[derive(Clone)]
pub struct BufferArg {
    pub handle: Handle,
    pub words: usize,
}
impl BufferArg {
    pub fn new(handle: Handle, words: usize) -> Self {
        assert!(words as u64 <= handle.size_in_used() / 4);
        Self { handle, words }
    }
    pub fn len(&self) -> usize {
        self.words
    }
}

#[derive(Default)]
pub struct KernelLauncher {
    buffers: Vec<BufferArg>,
    words: Vec<u32>,
    decimals: Vec<f32>,
}
pub trait ScalarArg: Sized {
    fn register(self, launcher: &mut KernelLauncher);
}
impl ScalarArg for u32 {
    fn register(self, l: &mut KernelLauncher) {
        l.words.push(self)
    }
}
impl ScalarArg for f32 {
    fn register(self, l: &mut KernelLauncher) {
        l.decimals.push(self)
    }
}
impl KernelLauncher {
    pub fn register_scalar<T: ScalarArg>(&mut self, value: T) {
        value.register(self)
    }
    pub fn register_buffer(&mut self, value: BufferArg) {
        self.buffers.push(value)
    }
    pub(crate) fn launch(
        self,
        client: &Client,
        grid: Grid,
        width: u32,
        key: crate::system::StageKey,
    ) {
        let count = self.buffers.len();
        let words = self.words.len();
        let mut args: Vec<_> = self
            .buffers
            .iter()
            .flat_map(|b| [0, b.words as u32])
            .collect();
        args.extend(self.words);
        args.extend(self.decimals.into_iter().map(f32::to_bits));
        let arg_count = args.len().max(1);
        let buffers = self
            .buffers
            .into_iter()
            .map(|b| b.handle)
            .collect::<Vec<_>>();
        client.dispatch(grid, width, key, &buffers, args, |stage| {
            let mut builder = KernelBuilder::new(*client.properties());
            stage.expand(&mut builder, width);
            assert_eq!(builder.buffers, count);
            match builder.scope.refusal.take() {
                Some(reason) => Err(reason),
                None => Ok(builder
                    .scope
                    .finish(width, count, words)
                    .replace("ARGCOUNT", &arg_count.to_string())
                    .replace("PARAMS", &(count * 2).to_string())),
            }
        });
    }
}

pub struct Window {
    pub start: NativeExpand<usize>,
    pub length: NativeExpand<usize>,
}
#[derive(Default)]
pub struct InputRow {
    pub words: Vec<NativeExpand<u32>>,
    pub decimals: Vec<NativeExpand<f32>>,
    pub windows: Vec<Window>,
}
#[derive(Default)]
pub struct KernelBuilder {
    pub scope: Scope,
    pub buffers: usize,
    words: usize,
    decimals: usize,
    pub row: Option<InputRow>,
}
impl KernelBuilder {
    pub fn new(properties: Properties) -> Self {
        Self {
            scope: Scope::new(properties),
            ..Default::default()
        }
    }
}
impl LaunchArg for u32 {
    type RuntimeArg = u32;
    type CompilationArg = ();
    fn register(v: u32, l: &mut KernelLauncher) {
        l.words.push(v)
    }
    fn expand(_: &(), b: &mut KernelBuilder) -> NativeExpand<u32> {
        let at = b.words;
        b.words += 1;
        match b.row.as_mut() {
            Some(row) => row.words.remove(0),
            None => b.scope.value(format!("args[PARAMS + {at}]")),
        }
    }
}
impl LaunchArg for f32 {
    type RuntimeArg = f32;
    type CompilationArg = ();
    fn register(v: f32, l: &mut KernelLauncher) {
        l.decimals.push(v)
    }
    fn expand(_: &(), b: &mut KernelBuilder) -> NativeExpand<f32> {
        let at = b.decimals;
        b.decimals += 1;
        match b.row.as_mut() {
            Some(row) => row.decimals.remove(0),
            None => b
                .scope
                .value(format!("bitcast<f32>(args[PARAMS + DECIMALS + {at}])")),
        }
    }
}
impl<T: Element> LaunchArg for Box<[T]> {
    type RuntimeArg = BufferArg;
    type CompilationArg = ();
    fn register(input: BufferArg, l: &mut KernelLauncher) {
        l.register_buffer(input)
    }
    fn expand(_: &(), b: &mut KernelBuilder) -> Slice<T> {
        let id = b.buffers;
        b.buffers += 1;
        b.scope.global(format!(
            "@group(0) @binding({id}) var<storage, read_write> data{id}:array<{}>;\n",
            T::TYPE
        ));
        let base = b.scope.value(format!("args[{}]", 2 * id));
        let window = match b.row.as_mut() {
            Some(row) => {
                let window = row.windows.remove(0);
                Window {
                    start: window.start.__expand_add_method(&b.scope, base),
                    ..window
                }
            }
            None => Window {
                start: base,
                length: b.scope.value(format!("args[{}]", 2 * id + 1)),
            },
        };
        Slice::storage(id, window.start, window.length)
    }
}
impl<T: LaunchArg> LaunchArg for Option<T> {
    type RuntimeArg = Option<T::RuntimeArg>;
    type CompilationArg = Option<T::CompilationArg>;
    fn register(input: Self::RuntimeArg, l: &mut KernelLauncher) -> Self::CompilationArg {
        input.map(|v| T::register(v, l))
    }
    fn expand(plan: &Self::CompilationArg, b: &mut KernelBuilder) -> Self::ExpandType {
        plan.as_ref().map(|p| T::expand(p, b))
    }
}
