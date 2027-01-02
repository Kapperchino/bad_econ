use super::{Ref, RefExpand};
use bad_econ_compute::kernel::prelude::*;
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatticeShape {
    width: usize,
    height: usize,
}

impl LatticeShape {
    pub const fn new(width: usize, height: usize) -> Self {
        assert!(width > 0 && height > 0, "a lattice has at least one cell");
        Self { width, height }
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub const fn rows(self) -> usize {
        self.width * self.height
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    Back,
    Stay,
    Ahead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reaching {
    Edges,
    EdgesAndCorners,
}

impl Reaching {
    fn steps(self) -> Vec<[Step; 2]> {
        use Step::{Ahead, Back, Stay};
        let edges = [[Stay, Back], [Back, Stay], [Ahead, Stay], [Stay, Ahead]];
        let corners = [[Back, Back], [Ahead, Back], [Back, Ahead], [Ahead, Ahead]];
        match self {
            Self::Edges => edges.to_vec(),
            Self::EdgesAndCorners => [edges, corners].concat(),
        }
    }
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Lattice {
    pub width: u32,
    pub height: u32,
}

#[device_fn]
fn stepped(at: u32, size: u32, #[comptime] step: Step) -> u32 {
    match comptime!(step) {
        Step::Back => select(at == 0, size, at) - 1,
        Step::Stay => at,
        Step::Ahead => select(at + 1 == size, 0u32, at + 1),
    }
}

#[device_fn]
fn shifted(at: u32, size: u32, by: i32) -> u32 {
    u32::cast_from((i32::cast_from(at) + by).mod_floor(i32::cast_from(size)))
}

#[device_fn]
impl Lattice {
    pub fn new(width: u32, rows: u32) -> Lattice {
        Lattice {
            width,
            height: rows / max(width, 1),
        }
    }

    pub fn x(&self, row: u32) -> u32 {
        row % self.width
    }

    pub fn y(&self, row: u32) -> u32 {
        row / self.width
    }

    pub fn cell(&self, x: u32, y: u32) -> u32 {
        x % self.width + (y % self.height) * self.width
    }

    pub fn beside(&self, row: u32, right: i32, down: i32) -> u32 {
        shifted(self.x(row), self.width, right)
            + shifted(self.y(row), self.height, down) * self.width
    }

    #[allow(dead_code)]
    fn step(&self, x: u32, y: u32, #[comptime] right: Step, #[comptime] down: Step) -> u32 {
        stepped(x, self.width, right) + stepped(y, self.height, down) * self.width
    }

    pub fn surrounding<T: 'static>(
        &self,
        row: u32,
        #[comptime] reaching: Reaching,
    ) -> Surrounding<T> {
        Surrounding::<T> {
            lattice: *self,
            x: self.x(row),
            y: self.y(row),
            reaching,
            table: comptime!(PhantomData),
        }
    }
}

#[derive(KernelType)]
#[allow(dead_code)]
pub struct Surrounding<T: 'static> {
    lattice: Lattice,
    x: u32,
    y: u32,
    #[fixed]
    reaching: Reaching,
    #[fixed]
    table: PhantomData<T>,
}

impl<T: 'static> IntoIterator for Surrounding<T> {
    type Item = Ref<T>;
    type IntoIter = std::vec::IntoIter<Ref<T>>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

impl<T: 'static> Iterable for SurroundingExpand<T> {
    type Item = RefExpand<T>;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.reaching.steps().into_iter().for_each(|[right, down]| {
            let row = self
                .lattice
                .__expand_step_method(scope, self.x, self.y, right, down);
            body(scope, Ref::<T>::__expand_new(scope, row));
        });
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(scope, body);
    }

    fn const_len(&self) -> Option<usize> {
        Some(self.reaching.steps().len())
    }
}
