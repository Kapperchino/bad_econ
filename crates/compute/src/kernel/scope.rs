use super::{
    Assign, Capture, KernelBuiltin, KernelElement, KernelLayout, NativeExpand, ShaderPrimitive,
    Symbol,
    instruction::{Instruction, Operation},
    lower::Lower,
};
use crate::runtime::Properties;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

#[derive(Default)]
struct Code {
    body: Vec<Instruction>,
    modified: BTreeSet<usize>,
    buffers: Vec<KernelElement>,
    scopes: Vec<usize>,
    parents: Vec<usize>,
    shared: Vec<Scratch>,
    writes: BTreeSet<usize>,
    branches: Vec<usize>,
    aliases: std::collections::HashMap<usize, usize>,
}
struct Scratch {
    ty: KernelElement,
    count: usize,
    id: usize,
    live: bool,
}
#[derive(Default)]
pub struct Scope {
    code: RefCell<Code>,
    id: Cell<usize>,
    pub operations: Cell<usize>,
    pub private_words: Cell<usize>,
    pub positions: Cell<usize>,
    pub loads: Cell<usize>,
    pub stores: Cell<usize>,
    pub refusal: RefCell<Option<String>>,
    properties: Properties,
}

impl Scope {
    pub fn new(properties: Properties) -> Self {
        Self {
            properties,
            ..Default::default()
        }
    }
    pub fn properties(&self) -> Properties {
        self.properties
    }
    pub fn positioned(&self) {
        self.positions.update(|n| n + 1);
    }
    pub fn builtin(&self, name: KernelBuiltin) -> NativeExpand<u32> {
        self.positioned();
        self.value(Operation::Builtin(name))
    }
    pub fn id_value(&self) -> usize {
        self.id.get()
    }
    pub fn alias(&self, id: usize, source: usize) {
        self.code.borrow_mut().aliases.insert(id, source);
    }
    pub fn invalidate(&self, id: usize) {
        let mut code = self.code.borrow_mut();
        code.aliases.remove(&id);
        code.modified.insert(id);
    }
    pub fn original(&self, row: NativeExpand<u32>) -> NativeExpand<u32> {
        let code = self.code.borrow();
        match row {
            NativeExpand::Value(id) | NativeExpand::Local(id) => {
                std::iter::successors(Some(id), |id| code.aliases.get(id).copied())
                    .last()
                    .map(NativeExpand::Value)
                    .unwrap()
            }
            _ => row,
        }
    }
    pub fn id(&self) -> usize {
        self.id.replace(self.id.get() + 1)
    }
    pub fn block(&self) -> usize {
        self.code
            .borrow()
            .scopes
            .last()
            .copied()
            .unwrap_or_default()
    }
    pub fn parent(&self, id: usize) -> Option<usize> {
        self.code.borrow().parents.get(id.checked_sub(1)?).copied()
    }
    pub fn blocks(&self) -> usize {
        self.code.borrow().parents.len()
    }
    pub(super) fn compound<T>(&self, cost: usize, build: impl FnOnce() -> T) -> T {
        let total = self.operations.get().saturating_add(cost);
        let result = build();
        self.operations.set(total);
        result
    }
    pub(super) fn emit(&self, instruction: Instruction) {
        self.operations
            .update(|n| n.saturating_add(instruction.cost()));
        self.code.borrow_mut().body.push(instruction);
    }
    pub(super) fn value<T>(&self, op: Operation) -> NativeExpand<T> {
        let id = self.id();
        self.emit(Instruction::Define { id, op });
        NativeExpand::Value(id)
    }
    pub fn local<T: ShaderPrimitive>(&self, initial: NativeExpand<T>) -> NativeExpand<T> {
        let id = self.id();
        if let NativeExpand::Local(source) | NativeExpand::Value(source) = initial {
            self.alias(id, source);
        }
        self.emit(Instruction::Bind {
            id,
            ty: T::KIND,
            initial: initial.operand(),
        });
        NativeExpand::Local(id)
    }
    pub(super) fn storage(&self, ty: KernelElement) {
        self.code.borrow_mut().buffers.push(ty);
    }
    pub(super) fn scratch(&self, ty: KernelElement, count: usize) -> usize {
        let mut code = self.code.borrow_mut();
        match code
            .shared
            .iter_mut()
            .find(|slot| !slot.live && slot.ty == ty && slot.count == count)
        {
            Some(slot) => {
                slot.live = true;
                slot.id
            }
            None => {
                let id = self.id();
                code.shared.push(Scratch {
                    ty,
                    count,
                    id,
                    live: true,
                });
                id
            }
        }
    }
    pub fn release_shared(&self) {
        self.code
            .borrow_mut()
            .shared
            .iter_mut()
            .for_each(|slot| slot.live = false);
    }
    pub fn written(&self, id: usize) -> bool {
        self.code.borrow().writes.contains(&id)
    }
    pub fn write(&self, id: usize) {
        self.stores.update(|n| n + 1);
        self.code.borrow_mut().writes.insert(id);
    }
    fn start(&self, head: Instruction) {
        self.emit(head);
        let parent = self.block();
        let mut code = self.code.borrow_mut();
        code.parents.push(parent);
        let id = code.parents.len();
        code.scopes.push(id);
    }
    pub fn begin_if(&self, cond: NativeExpand<bool>) {
        self.start(Instruction::If(cond.operand()));
    }
    pub fn begin_loop(&self) {
        self.start(Instruction::Loop);
    }
    pub fn condition(&self, cond: NativeExpand<bool>) {
        self.emit(Instruction::Condition(cond.operand()));
    }
    pub fn end(&self) {
        self.emit(Instruction::End);
        self.code.borrow_mut().scopes.pop().unwrap();
    }
    pub fn branch(&self, cond: NativeExpand<bool>) -> usize {
        let at = self.code.borrow().body.len();
        self.begin_if(cond);
        at
    }
    pub fn otherwise(&self) {
        let mut code = self.code.borrow_mut();
        let end = code.body.len();
        code.branches.push(end);
        code.scopes.pop().unwrap();
        drop(code);
        self.start(Instruction::Else);
    }
    pub fn join<T: Symbol + Assign>(&self, at: usize, yes: T, no: T) -> T {
        let split = self.code.borrow_mut().branches.pop().unwrap();
        let otherwise = self.code.borrow_mut().body.split_off(split);
        let first = self.code.borrow_mut().body.split_off(at);
        let mut output = yes.capture(self, Capture::Declare);
        self.code.borrow_mut().body.extend(first);
        output.__expand_assign_method(self, yes);
        self.code.borrow_mut().body.extend(otherwise);
        output.__expand_assign_method(self, no);
        self.end();
        output.capture(self, Capture::Read)
    }
    pub(super) fn finish(self, width: u32, layout: KernelLayout) -> naga::Module {
        let code = self.code.into_inner();
        let mut lower = Lower::new(layout, &code.buffers, self.id.get());
        for slot in code.shared {
            lower.shared(slot.id, slot.ty, slot.count);
        }
        for instruction in code.body {
            lower.instruction(instruction, &code.modified);
        }
        lower.finish(width)
    }
}
pub fn if_expand(scope: &Scope, cond: NativeExpand<bool>, body: impl FnOnce(&Scope)) {
    scope.begin_if(cond);
    body(scope);
    scope.end();
}
