use super::{Column, ColumnLoad, Domain, TableName};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::storage::{codes::Code, tiles::Words};
use bad_econ_words::codes::WordCode;
use std::marker::PhantomData;

const CELL_AXIS_BITS: u32 = 16;
const CELL_AXIS_MASK: u32 = (1 << CELL_AXIS_BITS) - 1;

#[derive(KernelType)]
pub struct Ref<T: 'static> {
    row: u32,
    #[fixed]
    table: PhantomData<T>,
}

super::phantom_copy!(Ref, RefExpand);

impl<T: 'static> Assign for RefExpand<T> {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.row.__expand_assign_method(scope, value.row);
    }
}

#[device_fn]
impl<T: 'static> Ref<T> {
    pub fn new(row: u32) -> Ref<T> {
        Ref::<T> {
            row,
            table: comptime!(PhantomData),
        }
    }

    pub fn beside<U: 'static>(row: Ref<U>) -> Ref<T> {
        Ref::<T>::new(row.row())
    }

    pub fn row(&self) -> u32 {
        self.row
    }

    pub fn as_reference(&self) -> Ref<T> {
        Ref::<T>::new(self.row)
    }
}

#[derive(KernelType)]
pub struct Link<T: 'static> {
    stored: u32,
    #[fixed]
    table: PhantomData<T>,
}

super::phantom_copy!(Link, LinkExpand);

impl<T: 'static> Assign for LinkExpand<T> {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.stored.__expand_assign_method(scope, value.stored);
    }
}

#[device_fn]
impl<T: 'static> Link<T> {
    pub fn stored(stored: u32) -> Link<T> {
        Link::<T> {
            stored,
            table: comptime!(PhantomData),
        }
    }

    pub fn none() -> Link<T> {
        Link::<T>::stored(0u32)
    }

    pub fn some(target: Ref<T>) -> Link<T> {
        Link::<T>::stored(target.row() + 1)
    }

    pub fn is_some(&self) -> bool {
        self.stored != 0
    }

    pub fn target(&self) -> Ref<T> {
        Ref::<T>::new(max(self.stored, 1) - 1)
    }
}

#[derive(KernelType)]
pub struct Unique<T: 'static> {
    row: u32,
    #[fixed]
    table: PhantomData<T>,
}

super::phantom_copy!(Unique, UniqueExpand);

impl<T: 'static> Assign for UniqueExpand<T> {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        self.row.__expand_assign_method(scope, value.row);
    }
}

#[device_fn]
impl<T: 'static> Unique<T> {
    pub(crate) fn assume(target: Ref<T>) -> Unique<T> {
        Unique::<T> {
            row: target.row(),
            table: comptime!(PhantomData),
        }
    }

    pub fn beside<U: 'static>(row: Unique<U>) -> Unique<T> {
        Unique::<T>::assume(Ref::<T>::new(row.row()))
    }

    pub fn row(&self) -> u32 {
        self.row
    }

    pub fn as_reference(&self) -> Ref<T> {
        Ref::<T>::new(self.row)
    }

    pub fn target(&self) -> Ref<T> {
        Ref::<T>::new(self.row)
    }
}

pub trait LinksTo {
    type Target: 'static;
}

impl<T: 'static> LinksTo for Ref<T> {
    type Target = T;
}

impl<T: 'static> LinksTo for Link<T> {
    type Target = T;
}

impl<T: 'static> LinksTo for Unique<T> {
    type Target = T;
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Cell {
    packed: u32,
}

#[device_fn]
impl Cell {
    pub fn new(x: u32, y: u32) -> Cell {
        Cell {
            packed: x | (y << CELL_AXIS_BITS),
        }
    }

    pub fn packed(packed: u32) -> Cell {
        Cell { packed }
    }

    pub fn x(&self) -> u32 {
        self.packed & CELL_AXIS_MASK
    }

    pub fn y(&self) -> u32 {
        self.packed >> CELL_AXIS_BITS
    }
}

#[device_fn]
impl<T: 'static> ColumnLoad for Ref<T> {
    fn load(words: &Words, at: u32) -> Ref<T> {
        Ref::<T>::new(words.get(at))
    }

    fn store(words: &mut Words, at: u32, value: Ref<T>) {
        words.set(at, value.row);
    }

    fn vacant(value: &Ref<T>) -> bool {
        value.row == 0
    }
}

#[device_fn]
impl<T: 'static> ColumnLoad for Link<T> {
    fn load(words: &Words, at: u32) -> Link<T> {
        Link::<T>::stored(words.get(at))
    }

    fn store(words: &mut Words, at: u32, value: Link<T>) {
        words.set(at, value.stored);
    }

    fn vacant(value: &Link<T>) -> bool {
        value.stored == 0
    }
}

#[device_fn]
impl<T: 'static> ColumnLoad for Unique<T> {
    fn load(words: &Words, at: u32) -> Unique<T> {
        Unique::<T>::assume(Link::<T>::stored(words.get(at)).target())
    }

    fn store(words: &mut Words, at: u32, value: Unique<T>) {
        words.set(at, value.row() + 1);
    }

    fn vacant(value: &Unique<T>) -> bool {
        value.row() + 1 == 0
    }
}

#[device_fn]
impl ColumnLoad for Cell {
    fn load(words: &Words, at: u32) -> Cell {
        Cell::packed(words.get(at))
    }

    fn store(words: &mut Words, at: u32, value: Cell) {
        words.set(at, value.packed);
    }

    fn vacant(value: &Cell) -> bool {
        value.packed == 0
    }
}

#[device_fn]
impl<E: WordCode> ColumnLoad for Code<E> {
    fn load(words: &Words, at: u32) -> Code<E> {
        Code::<E>::load(words.get(at))
    }

    fn store(words: &mut Words, at: u32, value: Code<E>) {
        words.set(at, value.bits());
    }

    fn vacant(value: &Code<E>) -> bool {
        value.bits() == 0
    }
}

impl<T: TableName> crate::index::Sortable for Ref<T> {
    const KEY: bad_econ_compute::system::NumericKey =
        bad_econ_compute::system::NumericKey::Unsigned;
}

impl<T: TableName> Column for Ref<T> {
    const WORDS: usize = 1;
    const LINK_BIAS: u32 = 0;
    type Host = u32;

    fn encode(host: u32, words: &mut Vec<u32>) {
        words.push(host);
    }

    fn decode(words: &[u32]) -> u32 {
        words[0]
    }

    fn domain() -> Domain {
        Domain::Rows(T::NAME)
    }
}

impl<T: TableName> Column for Link<T> {
    const WORDS: usize = 1;
    type Host = Option<u32>;

    fn encode(host: Option<u32>, words: &mut Vec<u32>) {
        words.push(host.map_or(0, |row| row + 1));
    }

    fn decode(words: &[u32]) -> Option<u32> {
        words[0].checked_sub(1)
    }

    fn domain() -> Domain {
        Domain::Links(T::NAME)
    }
}

impl<T: TableName> Column for Unique<T> {
    const WORDS: usize = 1;
    type Host = u32;

    fn encode(host: u32, words: &mut Vec<u32>) {
        words.push(host + 1);
    }

    fn decode(words: &[u32]) -> u32 {
        words[0].saturating_sub(1)
    }

    fn domain() -> Domain {
        Domain::Links(T::NAME)
    }
}

impl Column for Cell {
    const WORDS: usize = 1;
    type Host = (u16, u16);

    fn encode((x, y): (u16, u16), words: &mut Vec<u32>) {
        words.push(u32::from(x) | u32::from(y) << CELL_AXIS_BITS);
    }

    fn decode(words: &[u32]) -> (u16, u16) {
        (
            (words[0] & CELL_AXIS_MASK) as u16,
            (words[0] >> CELL_AXIS_BITS) as u16,
        )
    }
}

impl<E: WordCode> Column for Code<E> {
    const WORDS: usize = 1;
    type Host = u32;

    fn encode(host: u32, words: &mut Vec<u32>) {
        words.push(host);
    }

    fn decode(words: &[u32]) -> u32 {
        words[0]
    }

    fn domain() -> Domain {
        Domain::Codes(E::ALL.iter().map(|code| code.word() + 1).max().unwrap_or(1))
    }
}
