use super::{Assign, Capture, NativeExpand, ShaderPrimitive, Symbol};
use crate::runtime::Properties;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;

enum Statement {
    Instruction(String),
    Binding { id: usize, declaration: String },
}
#[derive(Default)]
struct Code {
    body: Vec<Statement>,
    modified: BTreeSet<usize>,
    globals: String,
    scopes: Vec<usize>,
    parents: Vec<usize>,
    shared: Vec<Scratch>,
    writes: BTreeSet<usize>,
    branches: Vec<usize>,
    aliases: std::collections::HashMap<usize, usize>,
}
struct Scratch {
    ty: &'static str,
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
    pub fn builtin(&self, name: &str) -> NativeExpand<u32> {
        self.positioned();
        self.value(name.to_owned())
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
    pub fn emit(&self, line: String) {
        let instructions = line
            .split_whitespace()
            .filter(|op| {
                matches!(
                    *op,
                    "+" | "-"
                        | "*"
                        | "/"
                        | "%"
                        | "<<"
                        | ">>"
                        | "=="
                        | "<"
                        | ">"
                        | "!="
                        | "&&"
                        | "||"
                )
            })
            .count();
        self.operations
            .update(|n| n.saturating_add(1 + instructions));
        self.code
            .borrow_mut()
            .body
            .push(Statement::Instruction(line));
    }
    pub fn value<T>(&self, value: String) -> NativeExpand<T> {
        let id = self.id();
        self.emit(format!("let v{id} = {value};"));
        NativeExpand::Value(id)
    }
    pub fn local<T: ShaderPrimitive>(&self, initial: NativeExpand<T>) -> NativeExpand<T> {
        let id = self.id();
        if let NativeExpand::Local(source) | NativeExpand::Value(source) = initial {
            self.alias(id, source);
        }
        self.operations.update(|n| n.saturating_add(1));
        self.code.borrow_mut().body.push(Statement::Binding {
            id,
            declaration: format!(" v{id}: {} = {initial};", T::NAME),
        });
        NativeExpand::Local(id)
    }
    pub fn global(&self, decl: String) {
        self.code.borrow_mut().globals.push_str(&decl);
    }
    pub fn scratch(&self, ty: &'static str, count: usize) -> usize {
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
                code.globals
                    .push_str(&format!("var<workgroup> a{id}:array<{ty},{count}>;\n"));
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
    fn start(&self, head: String) {
        self.emit(head);
        let parent = self.block();
        let mut code = self.code.borrow_mut();
        code.parents.push(parent);
        let id = code.parents.len();
        code.scopes.push(id);
    }
    pub fn begin_if(&self, cond: NativeExpand<bool>) {
        self.start(format!("if ({cond}) {{"));
    }
    pub fn begin_loop(&self) {
        self.start("loop {".into());
    }
    pub fn condition(&self, cond: NativeExpand<bool>) {
        self.emit(format!("if (!{cond}) {{ break; }}"));
    }
    pub fn end(&self) {
        self.emit("}".into());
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
        drop(code);
        self.end();
        self.start("else {".into());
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
    pub fn finish(&self, width: u32, params: usize, words: usize) -> String {
        let code = self.code.borrow();
        let globals = &code.globals;
        let mut body = String::new();
        for statement in &code.body {
            match statement {
                Statement::Instruction(text) => body.push_str(text),
                Statement::Binding { id, declaration } => {
                    let keyword = match code.modified.contains(id) {
                        true => "var",
                        false => "let",
                    };
                    body.push_str(keyword);
                    body.push_str(declaration);
                }
            }
            body.push('\n');
        }
        let body = body.replace("DECIMALS", &words.to_string());
        let subgroup = match body.contains("subgroup") {
            true => {
                ", @builtin(subgroup_size) subgroupWidth:u32, @builtin(subgroup_invocation_id) subgroupLane:u32"
            }
            false => "",
        };
        format!("{globals}
@group(0) @binding({params}) var<storage,read> args:array<u32,ARGCOUNT>;
@compute @workgroup_size({width}) fn run(@builtin(local_invocation_index) unit:u32,@builtin(workgroup_id) gid:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>{subgroup}) {{
let groupIndex=gid.x+grid.x*(gid.y+grid.y*gid.z);
{body}
}}")
    }
}
pub fn if_expand(scope: &Scope, cond: NativeExpand<bool>, body: impl FnOnce(&Scope)) {
    scope.begin_if(cond);
    body(scope);
    scope.end();
}
