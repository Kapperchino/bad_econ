use crate::{
    fault::{ArithmeticOverflow, DanglingReference, FaultId, Faults},
    system::Group,
};
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Match {
    pub index: u32,
    pub key: u32,
}

#[cube]
impl Match {
    pub fn found(&self) -> bool {
        self.index != u32::MAX
    }

    pub fn index_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.index, fallback)
    }

    pub fn key_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.key, fallback)
    }
}

#[cube]
pub fn best(group: &Group, key: u32, index: u32, #[comptime] order: Order) -> Match {
    let key_best = match comptime!(order) {
        Order::Ascending => group.minimum(key),
        Order::Descending => group.maximum(key),
    };
    let first = group.minimum(select(key == key_best, index, u32::MAX));
    Match {
        index: first,
        key: key_best,
    }
}

#[derive(Clone, Copy)]
pub enum Order {
    Ascending,
    Descending,
}

#[cube]
pub fn add(total: u64, amount: u64, faults: &mut Faults) -> u64 {
    let sum = total + amount;
    faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), sum < total);
    sum
}

#[cube]
pub fn total(group: &Group, value: u64, faults: &mut Faults) -> u64 {
    let low = group.sum64(value & 0xffff_ffffu64);
    let high = group.sum64(value >> 32u64) + (low >> 32u64);
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        high > 0xffff_ffffu64,
    );
    (high << 32u64) | (low & 0xffff_ffffu64)
}

#[cube]
pub fn total32(group: &Group, value: u64, faults: &mut Faults) -> u32 {
    let sum = group.sum64(value);
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        sum > 0xffff_ffffu64,
    );
    u32::cast_from(sum)
}

#[cube]
pub fn bucket(key: u32, #[comptime] count: usize, faults: &mut Faults) -> u32 {
    let width = comptime!(capacity(count) as u32);
    faults.raise(comptime!(FaultId::of::<DanglingReference>()), key >= width);
    min(key, width - 1)
}

#[derive(CubeType)]
pub struct Matches {
    keys: Array<u32>,
    indices: Array<u32>,
    #[cube(comptime)]
    count: usize,
    #[cube(comptime)]
    order: Order,
}

#[cube]
impl Matches {
    pub fn new(#[comptime] count: usize, #[comptime] order: Order) -> Matches {
        let empty = match comptime!(order) {
            Order::Ascending => u32::MAX.runtime(),
            Order::Descending => 0u32.runtime(),
        };
        Matches {
            keys: super::filled::<u32>(empty, comptime!(count)),
            indices: super::filled::<u32>(u32::MAX, comptime!(count)),
            count: comptime!(count),
            order: comptime!(order),
        }
    }

    pub(crate) fn from_index(
        input: &crate::index::IndexInput,
        #[comptime] capacity: u32,
        #[comptime] count: usize,
        #[comptime] order: Order,
    ) -> Matches {
        let mut keys = Array::<u32>::new(comptime!(count));
        let mut indices = Array::<u32>::new(comptime!(count));
        #[unroll]
        for slot in 0..comptime!(count) {
            indices[slot] = input.row(slot as u32);
            keys[slot] = input.row(comptime!(capacity) + slot as u32);
        }
        Matches {
            keys,
            indices,
            count: comptime!(count),
            order: comptime!(order),
        }
    }

    pub fn consider(&mut self, slot: u32, index: u32, key: u32) {
        let at = slot as usize;
        let previous = self.keys[at];
        let better = match comptime!(self.order) {
            Order::Ascending => key < previous,
            Order::Descending => key > previous,
        };
        if better || self.indices[at] == u32::MAX {
            self.keys[at] = key;
            self.indices[at] = index;
        }
    }

    pub fn finish(&mut self, group: &Group) {
        for slot in 0..comptime!(self.count) {
            let chosen = best(
                group,
                self.keys[slot],
                self.indices[slot],
                comptime!(self.order),
            );
            self.keys[slot] = chosen.key;
            self.indices[slot] = chosen.index;
        }
    }

    pub fn at(&self, key: u32) -> Match {
        let count = comptime!(self.count as u32);
        let slot = min(key, count - 1) as usize;
        Match {
            index: select(key < count, self.indices[slot], u32::MAX),
            key: self.keys[slot],
        }
    }

    pub fn count(&self) -> u32 {
        let mut total = 0u32;
        for slot in 0..comptime!(self.count) {
            total += u32::cast_from(self.indices[slot] != u32::MAX);
        }
        total
    }
}

#[derive(CubeType)]
pub struct Ranking {
    rows: Matches,
    seen: u32,
}

#[cube]
impl Ranking {
    pub fn new(#[comptime] count: usize, #[comptime] order: Order) -> Ranking {
        Ranking {
            rows: Matches::new(comptime!(count), comptime!(order)),
            seen: 0u32,
        }
    }

    pub fn insert(&mut self, index: u32, key: u32) {
        let mut row = index;
        let mut score = key;
        self.seen += 1;
        for slot in 0..comptime!(self.rows.count) {
            let previous = self.rows.keys[slot];
            let earlier = self.rows.indices[slot];
            let better = match comptime!(self.rows.order) {
                Order::Ascending => score < previous,
                Order::Descending => score > previous,
            };
            if better || (score == previous && row < earlier) {
                self.rows.keys[slot] = score;
                self.rows.indices[slot] = row;
                score = previous;
                row = earlier;
            }
        }
    }

    pub(crate) fn entry(&self, slot: u32) -> Match {
        self.rows.at(slot)
    }

    pub fn check_capacity(&self, group: &Group, faults: &mut Faults) {
        let limit = comptime!(self.rows.count as u32);
        faults.raise(
            comptime!(FaultId::of::<crate::table::SeatsExhausted>()),
            group.sum(self.seen) > limit,
        );
    }

    pub fn finish(&self, group: &Group) -> Matches {
        let mut ranked = Matches::new(comptime!(self.rows.count), comptime!(self.rows.order));
        let mut next = 0u32;
        for slot in 0..comptime!(self.rows.count) {
            let candidate = self.rows.at(next);
            let winner = best(
                group,
                candidate.key,
                candidate.index,
                comptime!(self.rows.order),
            );
            ranked.keys[slot] = winner.key;
            ranked.indices[slot] = winner.index;
            next += u32::cast_from(candidate.index == winner.index);
        }
        ranked
    }
}

#[derive(CubeType)]
pub struct Predicates {
    changes: Array<u32>,
    initial: u32,
    #[cube(comptime)]
    count: usize,
}

#[cube]
impl Predicates {
    pub fn new(#[comptime] count: usize, initial: u32) -> Predicates {
        Predicates {
            changes: super::filled::<u32>(0, comptime!(count)),
            initial,
            count: comptime!(count),
        }
    }

    pub fn decided(&self, key: u32) -> bool {
        self.changes[key as usize] != 0
    }

    pub fn mark(&mut self, key: u32) {
        self.changes[key as usize] = 1;
    }

    pub fn finish(&mut self, group: &Group) {
        for slot in 0..comptime!(self.count) {
            self.changes[slot] = group.maximum(self.changes[slot]);
        }
    }

    pub fn at(&self, key: u32) -> bool {
        let count = comptime!(self.count as u32);
        let changed = key < count && self.changes[min(key, count - 1) as usize] != 0;
        changed != (self.initial != 0)
    }
}

#[derive(CubeType)]
pub struct Totals {
    amounts: Array<u64>,
    #[cube(comptime)]
    count: usize,
}

#[cube]
impl Totals {
    pub fn new(#[comptime] count: usize) -> Totals {
        Totals {
            amounts: super::filled::<u64>(0, comptime!(count)),
            count: comptime!(count),
        }
    }

    pub fn include(&mut self, key: u32, value: u64, faults: &mut Faults) {
        self.amounts[key as usize] = add(self.amounts[key as usize], value, faults);
    }

    pub fn finish(&mut self, group: &Group, faults: &mut Faults) {
        for slot in 0..comptime!(self.count) {
            self.amounts[slot] = total(group, self.amounts[slot], faults);
        }
    }

    pub fn at(&self, key: u32) -> u64 {
        let count = comptime!(self.count as u32);
        select(
            key < count,
            self.amounts[min(key, count - 1) as usize],
            0u64,
        )
    }
}

#[cube]
pub fn first(group: &Group, index: u32) -> Match {
    let index = group.minimum(index);
    Match { index, key: index }
}

pub const fn span(start: u32, end: u32) -> usize {
    match end.saturating_sub(start) {
        0 => 1,
        width => width as usize,
    }
}

pub const fn capacity(count: usize) -> usize {
    assert!(count > 0 && count <= u32::MAX as usize);
    count
}

#[cube]
pub fn total_ticks(group: &Group, value: crate::Ticks, faults: &mut Faults) -> crate::Ticks {
    crate::storage::words::narrowed(total(group, crate::storage::words::native(value), faults))
}

pub enum Weight {
    Count(NativeExpand<u32>),
    Wide(NativeExpand<u64>),
}

impl From<NativeExpand<u32>> for Weight {
    fn from(value: NativeExpand<u32>) -> Self {
        Self::Count(value)
    }
}

impl From<NativeExpand<u64>> for Weight {
    fn from(value: NativeExpand<u64>) -> Self {
        Self::Wide(value)
    }
}

impl From<u32> for Weight {
    fn from(value: u32) -> Self {
        Self::Count(value.into())
    }
}

impl From<u64> for Weight {
    fn from(value: u64) -> Self {
        Self::Wide(value.into())
    }
}

#[derive(CubeType)]
pub struct Allocation {
    shares: crate::groups::Split,
    #[cube(comptime)]
    bits: u32,
}

impl Allocation {
    pub fn new<T: Int>(amount: u64, total: T) -> Self {
        Self::typed(amount, total)
    }

    pub fn __expand_new(
        scope: &Scope,
        amount: NativeExpand<u64>,
        total: Weight,
    ) -> AllocationExpand {
        match total {
            Weight::Count(value) => Self::__expand_typed::<u32>(scope, amount, value),
            Weight::Wide(value) => Self::__expand_typed::<u64>(scope, amount, value),
        }
    }
}

#[cube]
impl Allocation {
    fn typed<T: Int>(amount: u64, total: T) -> Self {
        Allocation {
            shares: crate::groups::Split::new(
                crate::storage::words::narrowed(amount),
                crate::storage::words::narrowed(u64::cast_from(total)),
            ),
            bits: comptime!(T::BITS),
        }
    }

    pub fn count(&mut self, weight: u64) -> crate::Ticks {
        self.shares.count(weight, comptime!(self.bits))
    }

    pub fn give(&mut self, count: crate::Ticks) -> u64 {
        self.shares.give(count, comptime!(self.bits))
    }

    pub fn interval(&mut self, group: &Group, weight: u64) -> crate::proof::Allocation {
        self.shares
            .interval(crate::storage::words::narrowed(weight), group)
    }

    pub fn within(&self, interval: &crate::proof::Allocation) -> u64 {
        crate::storage::words::native(self.shares.within(interval))
    }

    pub fn share(&mut self, weight: u64) -> u64 {
        if comptime!(self.bits == 32) {
            let count = self.count(weight);
            self.give(count)
        } else {
            crate::storage::words::native(self.shares.next(crate::storage::words::narrowed(weight)))
        }
    }

    pub fn next(&mut self, group: &Group, weight: u64) -> u64 {
        crate::storage::words::native(
            self.shares
                .next_across(crate::storage::words::narrowed(weight), group),
        )
    }
}

#[derive(CubeType)]
pub struct Prefix {
    consumed: u64,
}

#[cube]
impl Prefix {
    pub fn empty() -> Self {
        Prefix { consumed: 0u64 }
    }

    pub fn next(&mut self, group: &Group, weight: u64, faults: &mut Faults) -> u64 {
        let before = self.consumed + group.before64(weight);
        self.consumed = add(self.consumed, total(group, weight, faults), faults);
        before
    }
}

#[derive(CubeType)]
pub struct Context {
    group: Group,
    faults: Faults,
}

#[cube]
impl Context {
    pub fn new(group: Group, faults: Faults) -> Self {
        Context { group, faults }
    }

    pub fn group(&self) -> Group {
        self.group.clone()
    }

    pub fn faults(&self) -> Faults {
        self.faults.clone()
    }
}

#[derive(CubeType)]
pub struct Minimum {
    pub key: crate::Ticks,
    pub index: u32,
}

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Choice {
    score: crate::Ticks,
    order: u32,
    value: u32,
}

#[cube]
impl Choice {
    pub fn empty() -> Self {
        Choice {
            score: crate::storage::words::ticks(u32::MAX, u32::MAX),
            order: u32::MAX,
            value: 0,
        }
    }

    pub fn consider(&mut self, score: crate::Ticks, order: u32, value: u32) {
        if crate::storage::words::lt(score, self.score) {
            self.score = score;
            self.order = order;
            self.value = value;
        }
    }

    pub fn minimum(&self, context: Context) -> Minimum {
        self.query_with_minimum(context)
    }

    pub fn query_with_minimum(&self, context: Context) -> Minimum {
        let group = context.group();
        let key = group.least(self.score);
        let leads = crate::storage::words::equal(self.score, key);
        let index = group.minimum(select(leads, self.order, u32::MAX));
        Minimum {
            key,
            index: select(index == u32::MAX, 0, index),
        }
    }

    pub fn selected(&self, context: Context) -> u32 {
        self.query_with_selected(context)
    }

    pub fn query_with_selected(&self, context: Context) -> u32 {
        let group = context.group();
        let leads = crate::storage::words::equal(self.score, group.least(self.score));
        let first = group.minimum(select(leads, self.order, u32::MAX));
        group.minimum(select(self.order == first, self.value, u32::MAX))
    }
}

pub use query_with_measure as measure;

#[cube]
pub fn query_with_measure(
    values: &crate::parallel::reduction::Folded,
    context: Context,
) -> crate::storage::words::CheckedTicks {
    context.group.folded(values)
}

pub use bad_econ_compute::system::FunctionInfo;

#[doc(hidden)]
#[inline(always)]
pub fn describe_function(_info: FunctionInfo) {}

#[doc(hidden)]
pub mod describe_function {
    use super::*;
    pub fn expand(_scope: &Scope, info: FunctionInfo) {
        bad_econ_compute::system::function_info(info);
    }
}

struct Caller {
    faults: crate::fault::FaultsExpand,
    targets: Vec<std::any::TypeId>,
    nested: Vec<Forward>,
    group: <Group as CubeType>::ExpandType,
}

thread_local! {
    static CALLER: std::cell::RefCell<Option<Caller>> = const { std::cell::RefCell::new(None) };
}

struct Forward {
    target: std::any::TypeId,
    group: <Group as CubeType>::ExpandType,
}

#[doc(hidden)]
pub fn enter(_group: Group, _target: std::any::TypeId) {
    unreachable!()
}

#[doc(hidden)]
pub mod enter {
    use super::*;
    pub fn expand(
        _scope: &Scope,
        group: <Group as CubeType>::ExpandType,
        target: std::any::TypeId,
    ) {
        CALLER.with_borrow_mut(|state| {
            state
                .as_mut()
                .expect("forward a model calculation")
                .nested
                .push(Forward { target, group })
        });
    }
}

#[doc(hidden)]
pub fn leave() {
    unreachable!()
}

#[doc(hidden)]
pub mod leave {
    use super::*;
    pub fn expand(_scope: &Scope) {
        CALLER.with_borrow_mut(|state| {
            state
                .as_mut()
                .expect("finish a model calculation")
                .nested
                .pop()
                .expect("an open calculation");
        });
    }
}

#[doc(hidden)]
pub struct Binding(Option<Caller>);

impl Binding {
    pub fn new(unit: &bad_econ_compute::system::Unit<'_>, targets: &[std::any::TypeId]) -> Self {
        use bad_econ_compute::system::{Delegation, SystemParam, delegation};
        let group = match targets {
            [] => Group::__expand_alone(unit.scope),
            _ => {
                delegation(Delegation::Candidate);
                Group::fetch(unit)
            }
        };
        Self(CALLER.replace(Some(Caller {
            faults: Faults::of(unit),
            targets: targets.to_vec(),
            nested: Vec::new(),
            group,
        })))
    }
}

impl Drop for Binding {
    fn drop(&mut self) {
        CALLER.replace(self.0.take());
    }
}

#[doc(hidden)]
pub fn context(_target: Option<std::any::TypeId>) -> Context {
    unreachable!()
}

#[doc(hidden)]
pub mod context {
    use super::*;

    pub fn expand(scope: &Scope, target: Option<std::any::TypeId>) -> ContextExpand {
        use bad_econ_compute::system::{Delegation, delegation};
        CALLER.with_borrow(|caller| {
            let caller = caller
                .as_ref()
                .expect("call this calculation from a model rule");
            let group = match (caller.nested.last(), target) {
                (Some(pass), Some(id)) if pass.target == id => pass.group.clone(),
                (None, Some(id)) if caller.targets.contains(&id) => {
                    delegation(Delegation::Cooperative);
                    caller.group.clone()
                }
                _ => Group::__expand_alone(scope),
            };
            ContextExpand {
                group,
                faults: caller.faults.clone(),
            }
        })
    }
}

#[cube]
pub fn length(left: u32, right: u32, faults: &mut Faults) -> u32 {
    let count = left + right;
    faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), count < left);
    count
}

#[derive(CubeType)]
pub struct Collection<T: Numeric> {
    data: Array<T>,
    used: u32,
    #[cube(comptime)]
    capacity: usize,
}

#[cube]
impl<T: Numeric> Collection<T> {
    pub fn new(#[comptime] capacity: usize) -> Self {
        Collection::<T> {
            data: Array::<T>::new(capacity),
            used: 0u32,
            capacity: comptime!(capacity),
        }
    }

    pub fn push(&mut self, value: T, faults: &mut Faults) {
        let fits = self.used < comptime!(self.capacity as u32);
        faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), !fits);
        if fits {
            self.data[self.used as usize] = value;
            self.used += 1;
        }
    }

    pub fn count(&self) -> u32 {
        self.used
    }

    pub fn at(&self, index: u32) -> T {
        self.data[index as usize]
    }
}

pub const fn window_slots(groups: usize, width: usize) -> usize {
    capacity(capacity(groups) * capacity(width))
}

#[derive(CubeType)]
pub struct Windows {
    heads: Array<u32>,
    lengths: Array<u32>,
    totals: Array<u64>,
    values: Array<u64>,
    #[cube(comptime)]
    width: usize,
    #[cube(comptime)]
    groups: usize,
}

#[cube]
impl Windows {
    pub fn new(#[comptime] groups: usize, #[comptime] width: usize) -> Windows {
        Windows {
            lengths: super::filled::<u32>(0u32, comptime!(groups)),
            heads: super::filled::<u32>(0u32, comptime!(groups)),
            totals: super::filled::<u64>(0u64, comptime!(groups)),
            values: super::filled::<u64>(0u64, comptime!(window_slots(groups, width))),
            width: comptime!(width),
            groups: comptime!(groups),
        }
    }

    fn push(&mut self, group: u32, amount: u64) -> u64 {
        let head = self.heads[group as usize];
        let width = comptime!(self.width as u32);
        let slot = group * width + head;
        let old = self.values[slot as usize];
        self.values[slot as usize] = amount;
        self.heads[group as usize] = (head + 1) % width;
        self.lengths[group as usize] = min(width, self.lengths[group as usize] + 1);
        old
    }

    pub fn lag(&mut self, key: u32, amount: u64, faults: &mut Faults) -> u64 {
        let group = bucket(key, comptime!(self.groups), faults);
        self.push(group, amount)
    }

    pub fn include(&mut self, key: u32, amount: u64, faults: &mut Faults) -> u64 {
        let group = bucket(key, comptime!(self.groups), faults);
        let old = self.push(group, amount);
        let kept = self.totals[group as usize] - old;
        let next = add(kept, amount, faults);
        self.totals[group as usize] = next;
        next
    }

    pub fn mean(&mut self, key: u32, amount: u64, faults: &mut Faults) -> u64 {
        let group = bucket(key, comptime!(self.groups), faults);
        let total = self.include(group, amount, faults);
        total / u64::cast_from(self.lengths[group as usize])
    }

    fn extreme(
        &mut self,
        key: u32,
        amount: u64,
        faults: &mut Faults,
        #[comptime] order: Order,
    ) -> u64 {
        let group = bucket(key, comptime!(self.groups), faults);
        self.push(group, amount);
        let start = group * comptime!(self.width as u32);
        let mut result = amount;
        for offset in 0u32..self.lengths[group as usize] {
            let value = self.values[(start + offset) as usize];
            result = match comptime!(order) {
                Order::Ascending => min(result, value),
                Order::Descending => max(result, value),
            };
        }
        result
    }

    pub fn least(&mut self, key: u32, amount: u64, faults: &mut Faults) -> u64 {
        self.extreme(key, amount, faults, comptime!(Order::Ascending))
    }

    pub fn greatest(&mut self, key: u32, amount: u64, faults: &mut Faults) -> u64 {
        self.extreme(key, amount, faults, comptime!(Order::Descending))
    }
}
