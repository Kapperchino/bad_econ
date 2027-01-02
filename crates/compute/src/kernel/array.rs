use super::instruction::{Address, AtomicOp, Base, Instruction, Operation};
use super::{Capture, KernelElement, KernelType, NativeExpand, Scope, ShaderPrimitive, Symbol};
use naga::AtomicFunction;
use std::marker::PhantomData;

#[derive(Clone)]
pub struct Atomic<T>(PhantomData<T>);
pub struct Shared<T: ?Sized>(PhantomData<T>);
pub struct Array<T>(PhantomData<T>);

pub trait Element: 'static {
    const TYPE: KernelElement;
}
impl<T: ShaderPrimitive> Element for T {
    const TYPE: KernelElement = T::KIND;
}
impl Element for Atomic<u32> {
    const TYPE: KernelElement = KernelElement::Atomic;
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
                s.emit(Instruction::Copy {
                    id,
                    source: self.id,
                });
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
        s.emit(Instruction::Private {
            id,
            ty: T::TYPE,
            count,
        });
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
    fn address(&self, index: NativeExpand<usize>) -> Address {
        let base = match self.space {
            Space::Storage => Base::Storage {
                binding: self.id,
                start: self.start.operand(),
            },
            Space::Local | Space::Private => Base::Array(self.id),
        };
        Address {
            base,
            index: index.operand(),
        }
    }
}
impl<T: ShaderPrimitive> Slice<T> {
    pub fn read(&self, s: &Scope, index: NativeExpand<usize>) -> NativeExpand<T> {
        let load = Operation::Load(self.address(index));
        match self.space {
            Space::Local | Space::Private => s.value(load),
            Space::Storage => {
                s.loads.update(|n| n + 1);
                s.compound(3, || {
                    let value = s.value(load);
                    let inside = index.__expand_lt_method(s, self.length);
                    super::select(s, inside, value, NativeExpand::integer(0))
                })
            }
        }
    }
    pub fn write(&self, s: &Scope, index: NativeExpand<usize>, value: NativeExpand<T>) {
        let limit = match self.space {
            Space::Storage => {
                s.write(self.id);
                Some(self.length.operand())
            }
            Space::Local | Space::Private => None,
        };
        s.emit(Instruction::Store {
            address: self.address(index),
            value: value.operand(),
            limit,
        });
    }
}
pub struct AtomicAddress {
    address: Address,
}
impl Slice<Atomic<u32>> {
    pub fn read(&self, _: &Scope, index: NativeExpand<usize>) -> AtomicAddress {
        AtomicAddress {
            address: self.address(index),
        }
    }
}
macro_rules! fetch {
    ($($method:ident => $name:ident),*) => {$(
        pub fn $method(&self, s: &Scope, value: NativeExpand<u32>) -> NativeExpand<u32> {
            self.writing(s);
            s.value(Operation::Atomic(AtomicOp::Fetch(AtomicFunction::$name), self.address, value.operand()))
        }
    )*}
}
impl AtomicAddress {
    fn writing(&self, s: &Scope) {
        if let Base::Storage { binding, .. } = self.address.base {
            s.write(binding);
        }
    }
    pub fn __expand_store_method(&self, s: &Scope, value: NativeExpand<u32>) {
        self.writing(s);
        s.emit(Instruction::Store {
            address: self.address,
            value: value.operand(),
            limit: None,
        })
    }
    pub fn __expand_load_method(&self, s: &Scope) -> NativeExpand<u32> {
        s.value(Operation::Load(self.address))
    }
    pub fn __expand_compare_exchange_weak_method(
        &self,
        s: &Scope,
        old: NativeExpand<u32>,
        new: NativeExpand<u32>,
    ) -> NativeExpand<u32> {
        self.writing(s);
        s.value(Operation::Atomic(
            AtomicOp::Compare(old.operand()),
            self.address,
            new.operand(),
        ))
    }
    fetch!(
        __expand_fetch_add_method => Add,
        __expand_fetch_min_method => Min,
        __expand_fetch_max_method => Max,
        __expand_fetch_or_method => InclusiveOr,
        __expand_fetch_and_method => And
    );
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
