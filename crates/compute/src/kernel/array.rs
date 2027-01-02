use super::{Capture, KernelType, NativeExpand, Scope, ShaderPrimitive, Symbol};
use std::marker::PhantomData;

#[derive(Clone)]
pub struct Atomic<T>(PhantomData<T>);
pub struct Shared<T: ?Sized>(PhantomData<T>);
pub struct Array<T>(PhantomData<T>);

pub trait Element: 'static {
    const TYPE: &'static str;
}
impl<T: ShaderPrimitive> Element for T {
    const TYPE: &'static str = T::NAME;
}
impl Element for Atomic<u32> {
    const TYPE: &'static str = "atomic<u32>";
}

#[derive(Copy, Clone)]
enum Space {
    Storage,
    Local,
    Private,
}
pub struct Slice<T> {
    space: Space,
    id: usize,
    start: NativeExpand<usize>,
    length: NativeExpand<usize>,
    marker: PhantomData<T>,
}
impl<T> Copy for Slice<T> {}
impl<T> Clone for Slice<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Symbol for Slice<T> {
    fn capture(&self, s: &Scope, mode: Capture) -> Self {
        match (self.space, mode) {
            (Space::Private, Capture::Local | Capture::Read) => {
                let id = s.id();
                s.emit(format!("var a{id} = a{};", self.id));
                Self { id, ..*self }
            }
            _ => *self,
        }
    }
}
impl<T: Element> KernelType for [T] {
    type ExpandType = Slice<T>;
}
impl<T: Element> KernelType for Box<[T]> {
    type ExpandType = Slice<T>;
}
impl<T: Element> KernelType for Shared<[T]> {
    type ExpandType = Slice<T>;
}
impl<T: Element> KernelType for Array<T> {
    type ExpandType = Slice<T>;
}
impl<T: Element> Shared<[T]> {
    pub fn __expand_new_slice(s: &Scope, n: NativeExpand<usize>) -> Slice<T> {
        let count = n.constant().expect("fixed workgroup array length");
        Slice::local(s.scratch(T::TYPE, count), n)
    }
}
impl<T: Element> Array<T> {
    pub fn __expand_new(s: &Scope, n: NativeExpand<usize>) -> Slice<T> {
        let count = n.constant().expect("fixed private array length").max(1);
        let id = s.id();
        s.private_words
            .update(|n| n + count * size_of::<T>().div_ceil(4));
        s.emit(format!("var a{id}:array<{},{count}>;", T::TYPE));
        Slice {
            space: Space::Private,
            ..Slice::local(id, n)
        }
    }
}
impl<T: Element> Slice<T> {
    fn local(id: usize, length: NativeExpand<usize>) -> Self {
        Self {
            space: Space::Local,
            id,
            start: 0usize.into(),
            length,
            marker: PhantomData,
        }
    }
    pub fn storage(id: usize, start: NativeExpand<usize>, length: NativeExpand<usize>) -> Self {
        Self {
            space: Space::Storage,
            id,
            start,
            length,
            marker: PhantomData,
        }
    }
    pub fn __expand_len_method(&self, _: &Scope) -> NativeExpand<usize> {
        self.length
    }
    fn address(&self, index: NativeExpand<usize>) -> String {
        match self.space {
            Space::Storage => format!("data{}[{} + {index}]", self.id, self.start),
            Space::Local | Space::Private => format!("a{}[{index}]", self.id),
        }
    }
}
impl<T: ShaderPrimitive> Slice<T> {
    pub fn read(&self, s: &Scope, index: NativeExpand<usize>) -> NativeExpand<T> {
        let address = self.address(index);
        match self.space {
            Space::Local | Space::Private => s.value(address),
            Space::Storage => {
                s.loads.update(|n| n + 1);
                s.value(format!("select(0u, {address}, {index} < {})", self.length))
            }
        }
    }
    pub fn write(&self, s: &Scope, index: NativeExpand<usize>, value: NativeExpand<T>) {
        let address = self.address(index);
        match self.space {
            Space::Storage => {
                s.write(self.id);
                s.emit(format!(
                    "if ({index} < {}) {{ {address} = {value}; }}",
                    self.length
                ));
            }
            Space::Local | Space::Private => s.emit(format!("{address} = {value};")),
        }
    }
}
pub struct AtomicAddress {
    address: String,
    binding: Option<usize>,
}
impl Slice<Atomic<u32>> {
    pub fn read(&self, _: &Scope, index: NativeExpand<usize>) -> AtomicAddress {
        AtomicAddress {
            address: self.address(index),
            binding: matches!(self.space, Space::Storage).then_some(self.id),
        }
    }
}
macro_rules! fetch{
    ($($method:ident=>$name:literal),*)=>{$(
        pub fn $method(&self,s:&Scope,value:NativeExpand<u32>)->NativeExpand<u32>{
            self.writing(s);
            s.value(format!("{}(&{}, {value})",$name,self.address))
        }
    )*}
}
impl AtomicAddress {
    fn writing(&self, s: &Scope) {
        if let Some(binding) = self.binding {
            s.write(binding);
        }
    }
    pub fn __expand_store_method(&self, s: &Scope, value: NativeExpand<u32>) {
        self.writing(s);
        s.emit(format!("atomicStore(&{}, {value});", self.address))
    }
    pub fn __expand_load_method(&self, s: &Scope) -> NativeExpand<u32> {
        s.value(format!("atomicLoad(&{})", self.address))
    }
    pub fn __expand_compare_exchange_weak_method(
        &self,
        s: &Scope,
        old: NativeExpand<u32>,
        new: NativeExpand<u32>,
    ) -> NativeExpand<u32> {
        self.writing(s);
        s.value(format!(
            "atomicCompareExchangeWeak(&{}, {old},{new}).old_value",
            self.address
        ))
    }
    fetch!(__expand_fetch_add_method=>"atomicAdd",__expand_fetch_min_method=>"atomicMin",__expand_fetch_max_method=>"atomicMax",__expand_fetch_or_method=>"atomicOr",__expand_fetch_and_method=>"atomicAnd");
}

#[derive(Clone)]
pub struct FixedSequence<T>(PhantomData<T>);
pub type SequenceArg<T> = Vec<T>;
#[derive(Clone)]
pub struct SequenceValues<T>(Vec<T>);
impl<T: KernelType> KernelType for FixedSequence<T> {
    type ExpandType = SequenceValues<T::ExpandType>;
}
impl<T: Symbol> Symbol for SequenceValues<T> {
    fn capture(&self, s: &Scope, mode: Capture) -> Self {
        Self(self.0.iter().map(|v| v.capture(s, mode)).collect())
    }
}
impl<T: KernelType> FixedSequence<T> {
    pub fn __expand_new(_: &Scope) -> SequenceValues<T::ExpandType> {
        SequenceValues(Vec::new())
    }
}
impl<T> SequenceValues<T> {
    pub fn __expand_push_method(&mut self, _: &Scope, value: T) {
        self.0.push(value);
    }
    pub fn __expand_index_method(&self, _: &Scope, at: NativeExpand<usize>) -> &T {
        &self.0[at.constant().unwrap()]
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
}
impl<T: super::LaunchArg> super::LaunchArg for FixedSequence<T> {
    type RuntimeArg = Vec<T::RuntimeArg>;
    type CompilationArg = Vec<T::CompilationArg>;
    fn register(v: Self::RuntimeArg, l: &mut super::KernelLauncher) -> Self::CompilationArg {
        v.into_iter().map(|v| T::register(v, l)).collect()
    }
    fn expand(v: &Self::CompilationArg, b: &mut super::KernelBuilder) -> Self::ExpandType {
        SequenceValues(v.iter().map(|a| T::expand(a, b)).collect())
    }
}
