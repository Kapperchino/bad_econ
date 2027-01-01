use alloc::{vec, vec::Vec};
use core::sync::atomic::{AtomicUsize, Ordering};
use cubecl_common::collections::{HashMap, HashSet};
use cubecl_ir::{
    AddressSpace,
    dialect::memory::{IndexOp, LoadOp, StoreOp},
    interfaces::TypedExt,
    prelude::{Rewriter as _, *},
    types::{ArrayType, PointerType},
};
use pliron::{
    basic_block::BasicBlock, irbuild::listener::DummyListener, linked_list::ContainsLinkedList,
};

static ARRAYS: AtomicUsize = AtomicUsize::new(0);
static FORWARDED: AtomicUsize = AtomicUsize::new(0);
static DEAD: AtomicUsize = AtomicUsize::new(0);
static REUSED: AtomicUsize = AtomicUsize::new(0);
static DELAYED: AtomicUsize = AtomicUsize::new(0);

pub struct PrivateStorage {
    zeroed: fn(&Context, Ptr<Operation>) -> bool,
}

impl PrivateStorage {
    pub fn new(zeroed: fn(&Context, Ptr<Operation>) -> bool) -> Self {
        Self { zeroed }
    }

    pub fn counts() -> [(&'static str, usize); 5] {
        [
            ("private_arrays_analyzed", ARRAYS.load(Ordering::Relaxed)),
            ("private_load_forwarded", FORWARDED.load(Ordering::Relaxed)),
            ("private_store_dead", DEAD.load(Ordering::Relaxed)),
            ("private_words_reused", REUSED.load(Ordering::Relaxed)),
            ("private_load_delayed", DELAYED.load(Ordering::Relaxed)),
        ]
    }
}

#[pass_name]
impl Pass for PrivateStorage {
    fn run(
        &mut self,
        root: Ptr<Operation>,
        ctx: &mut Context,
        _: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut pass = Lower::default();
        pass.visit(ctx, root, self);
        Ok(pass.result)
    }
}

type Positions = HashMap<Ptr<Operation>, usize>;

struct Scratch {
    base: Value,
    initialized: Option<usize>,
    last: usize,
    words: usize,
}

fn position(ctx: &Context, mut user: Ptr<Operation>, positions: &Positions) -> Option<usize> {
    while !positions.contains_key(&user) {
        user = user.deref(ctx).get_parent_op(ctx)?;
    }
    positions.get(&user).copied()
}

impl Scratch {
    fn inspect(ctx: &Context, op: Ptr<Operation>, positions: &Positions) -> Option<Self> {
        let base = op.result(ctx);
        let ty = base.get_type(ctx).deref(ctx);
        let ptr = ty.downcast_ref::<PointerType>()?;
        (ptr.address_space == AddressSpace::Local && ptr.inner.deref(ctx).is::<ArrayType>())
            .then_some(())?;
        let words = ptr.inner.try_size(ctx)?.div_ceil(4);
        let mut last = 0;
        let mut first = usize::MAX;
        let mut initialized = None;
        for reference in base.uses(ctx) {
            let access = reference.user_op();
            let at = position(ctx, access, positions)?;
            first = first.min(at);
            last = last.max(at);
            if let Some(index) = access.as_op::<IndexOp>(ctx) {
                (index.base(ctx) == base).then_some(())?;
                let ptr = index.get_result(ctx);
                for usage in ptr.uses(ctx) {
                    let user = usage.user_op();
                    Self::direct(ctx, user, ptr)?;
                    last = last.max(position(ctx, user, positions)?);
                }
            } else {
                Self::direct(ctx, access, base)?;
                if access.is_op::<StoreOp>(ctx) && positions.contains_key(&access) {
                    initialized = Some(initialized.unwrap_or(usize::MAX).min(at));
                }
            }
        }
        ARRAYS.fetch_add(1, Ordering::Relaxed);
        Some(Self {
            base,
            initialized: initialized.filter(|&at| at == first),
            last,
            words,
        })
    }

    fn direct(ctx: &Context, op: Ptr<Operation>, ptr: Value) -> Option<()> {
        match op.as_op::<LoadOp>(ctx) {
            Some(load) => (load.ptr(ctx) == ptr).then_some(()),
            None => {
                let store = op.as_op::<StoreOp>(ctx)?;
                (store.ptr(ctx) == ptr && store.value(ctx) != ptr).then_some(())
            }
        }
    }

    fn unobserved(&self, ctx: &Context) -> Option<Vec<Ptr<Operation>>> {
        let mut writes = Vec::new();
        for reference in self.base.uses(ctx) {
            let access = reference.user_op();
            if let Some(index) = access.as_op::<IndexOp>(ctx) {
                for usage in index.get_result(ctx).uses(ctx) {
                    let user = usage.user_op();
                    user.as_op::<StoreOp>(ctx)?;
                    writes.push(user);
                }
            } else {
                access.as_op::<StoreOp>(ctx)?;
                writes.push(access);
            }
        }
        Some(writes)
    }
}

#[derive(Default)]
struct Lower {
    active: HashSet<Value>,
    rewriter: IRRewriter<DummyListener>,
    result: PassResult,
}

struct Write {
    ptr: Value,
    store: Ptr<Operation>,
    at: usize,
}

impl Lower {
    fn remove(&mut self, ctx: &mut Context, op: Ptr<Operation>) {
        self.rewriter.erase_operation(ctx, op);
        DEAD.fetch_add(1, Ordering::Relaxed);
        self.result.ir_changed |= IRStatus::Changed;
    }

    fn visit(&mut self, ctx: &mut Context, root: Ptr<Operation>, pass: &PrivateStorage) {
        for region in root.regions(ctx) {
            let blocks = region.deref(ctx).iter(ctx).collect::<Vec<_>>();
            for block in blocks {
                self.block(ctx, block, pass);
            }
        }
    }

    fn block(&mut self, ctx: &mut Context, block: Ptr<BasicBlock>, pass: &PrivateStorage) {
        let ops = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
        let mut positions = None;
        let mut loads = 0;
        let mut arrays = Vec::new();
        let mut writes = HashMap::<Value, Write>::new();
        for (at, &op) in ops.iter().enumerate() {
            if op.deref(ctx).num_regions() > 0 {
                writes.clear();
                self.visit(ctx, op, pass);
            } else if (pass.zeroed)(ctx, op)
                && let Some(array) = Scratch::inspect(
                    ctx,
                    op,
                    positions.get_or_insert_with(|| {
                        ops.iter()
                            .enumerate()
                            .map(|(i, &op)| (op, i))
                            .collect::<Positions>()
                    }),
                )
            {
                self.active.insert(array.base);
                arrays.push(array);
            } else if let Some(store) = op.as_op::<StoreOp>(ctx)
                && let Some(base) = element(ctx, store.ptr(ctx), &self.active)
            {
                let ptr = store.ptr(ctx);
                if let Some(old) = writes.insert(base, Write { ptr, store: op, at })
                    && (old.ptr == ptr || ptr == base)
                {
                    self.remove(ctx, old.store);
                }
            } else if let Some(load) = op.as_op::<LoadOp>(ctx)
                && let Some(base) = element(ctx, load.ptr(ctx), &self.active)
            {
                loads += 1;
                match writes.get(&base) {
                    Some(old)
                        if old.ptr != base && old.ptr == load.ptr(ctx) && at - old.at <= 24 =>
                    {
                        let value = old
                            .store
                            .as_op::<StoreOp>(ctx)
                            .expect("private write")
                            .value(ctx);
                        self.rewriter
                            .replace_operation_with_values(ctx, op, vec![value]);
                        FORWARDED.fetch_add(1, Ordering::Relaxed);
                        self.result.ir_changed |= IRStatus::Changed;
                    }
                    _ => {
                        writes.remove(&base);
                    }
                }
            }
        }
        if loads > 0 && ops.len() > 9 {
            let sites = positions
                .get_or_insert_with(|| ops.iter().enumerate().map(|(i, &op)| (op, i)).collect());
            self.delay(ctx, block, sites, &arrays);
        }
        if !arrays.is_empty() {
            for array in &arrays {
                self.active.remove(&array.base);
            }
            self.reuse(ctx, arrays);
        }
    }

    fn delay(
        &mut self,
        ctx: &mut Context,
        block: Ptr<BasicBlock>,
        positions: &Positions,
        arrays: &[Scratch],
    ) {
        let mut barrier = usize::MAX;
        let mut next_write = HashMap::new();
        let ops = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
        for op in ops.into_iter().rev() {
            if op.deref(ctx).num_regions() > 0 {
                barrier = positions[&op];
            } else if let Some(store) = op.as_op::<StoreOp>(ctx)
                && let Some(base) = element(ctx, store.ptr(ctx), &self.active)
            {
                next_write.insert(base, positions[&op]);
            } else if let Some(load) = op.as_op::<LoadOp>(ctx)
                && let Some(base) = element(ctx, load.ptr(ctx), &self.active)
                && load.ptr(ctx) != base
                && let [usage] = load.get_result(ctx).uses(ctx).as_slice()
                && let Some(&end) = positions.get(&usage.user_op())
                && arrays
                    .iter()
                    .all(|array| array.base != base || end <= array.last)
                && end > positions[&op] + 8
                && end <= barrier
                && end <= *next_write.get(&base).unwrap_or(&usize::MAX)
            {
                op.unlink(ctx);
                op.insert_before(ctx, usage.user_op());
                DELAYED.fetch_add(1, Ordering::Relaxed);
                self.result.ir_changed |= IRStatus::Changed;
            }
        }
    }

    fn reuse(&mut self, ctx: &mut Context, arrays: Vec<Scratch>) {
        let mut slots = Vec::<Scratch>::new();
        for array in arrays {
            let op = array.base.defining_op().expect("private array");
            if let Some(writes) = array.unobserved(ctx) {
                for store in writes {
                    self.remove(ctx, store);
                }
            } else if let Some(first) = array.initialized
                && let Some(slot) = slots
                    .iter_mut()
                    .find(|s| s.last < first && s.base.get_type(ctx) == array.base.get_type(ctx))
            {
                self.rewriter
                    .replace_operation_with_values(ctx, op, vec![slot.base]);
                slot.last = array.last;
                REUSED.fetch_add(array.words, Ordering::Relaxed);
                self.result.ir_changed |= IRStatus::Changed;
            } else {
                slots.push(array);
            }
        }
    }
}

fn element(ctx: &Context, ptr: Value, active: &HashSet<Value>) -> Option<Value> {
    let base = match ptr.defining_op()?.as_op::<IndexOp>(ctx) {
        Some(index) => index.base(ctx),
        None => ptr,
    };
    active.contains(&base).then_some(base)
}
