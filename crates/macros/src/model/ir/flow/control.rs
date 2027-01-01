use super::super::{Arm, Scalar};
use super::{
    graph::{End, Id, Kind, Label, Operation},
    locals::State,
    lower::Lower,
    types::Data,
};
use std::collections::BTreeMap;
use syn::{BinOp, Expr, Ident};

pub(super) struct Path {
    state: State,
    value: Id,
}

impl Path {
    fn at(lower: &Lower<'_>, value: Id) -> Self {
        Self {
            state: lower.state.clone(),
            value,
        }
    }
}

pub(super) struct Cycle {
    label: Option<Ident>,
    header: Label,
    merges: BTreeMap<Id, Id>,
    exits: Vec<Path>,
    exit: Label,
}

pub(super) enum Repeat<'a> {
    While(&'a Expr),
    For(&'a syn::Pat, Id),
    Forever,
}

fn split(lower: &mut Lower<'_>, test: Id) -> State {
    let yes = lower.graph.label();
    let no = lower.graph.label();
    lower.close(End::Branch { test, yes, no });
    lower.state.site = yes;
    State {
        site: no,
        ..lower.state.clone()
    }
}

fn join(lower: &mut Lower<'_>, mut outer: State, paths: Vec<Path>) -> Id {
    let exit = lower.graph.label();
    let paths = paths
        .into_iter()
        .filter(|path| lower.graph.open(path.state.site))
        .collect::<Vec<_>>();
    for path in &paths {
        lower.graph.close(path.state.site, End::Jump(exit));
    }
    outer.site = exit;
    finish(lower, outer, paths)
}

fn finish(lower: &mut Lower<'_>, mut outer: State, paths: Vec<Path>) -> Id {
    let exit = outer.site;
    let result = match paths.is_empty() {
        true => {
            lower.graph.close(exit, End::Unreachable);
            lower.unit
        }
        false => {
            for (key, version) in &mut outer.versions {
                *version = lower
                    .graph
                    .merge(exit, paths.iter().map(|p| p.state.versions[key]).collect());
            }
            lower
                .graph
                .merge(exit, paths.into_iter().map(|p| p.value).collect())
        }
    };
    lower.state = outer;
    result
}

pub(super) fn branch(lower: &mut Lower<'_>, branch: &syn::ExprIf) -> Id {
    let outer = lower.state.clone();
    let test = lower.expr(&branch.cond);
    let other = split(lower, test);
    lower.refine(&branch.cond, Arm::Then);
    if let Expr::Let(pattern) = &*branch.cond
        && let Some(&source) = lower.graph.defs[test.0].inputs.first()
    {
        lower.bind(&pattern.pat, source);
    }
    let yes = lower.block(&branch.then_branch);
    let yes = Path::at(lower, yes);
    lower.state = other;
    lower.refine(&branch.cond, Arm::Else);
    let no = branch
        .else_branch
        .as_ref()
        .map_or(lower.unit, |(_, expr)| lower.expr(expr));
    join(lower, outer, vec![yes, Path::at(lower, no)])
}

pub(super) fn short(lower: &mut Lower<'_>, binary: &syn::ExprBinary) -> Id {
    let first = lower.expr(&binary.left);
    let outer = lower.state.clone();
    let other = split(lower, first);
    let arm = match binary.op {
        BinOp::And(_) => Arm::Then,
        _ => Arm::Else,
    };
    let skipped = match arm {
        Arm::Then => other,
        Arm::Else => std::mem::replace(&mut lower.state, other),
    };
    lower.refine(&binary.left, arm);
    let second = lower.expr(&binary.right);
    join(
        lower,
        outer,
        vec![
            Path {
                state: skipped,
                value: first,
            },
            Path::at(lower, second),
        ],
    )
}

pub(super) fn selection(lower: &mut Lower<'_>, selection: &syn::ExprMatch) -> Id {
    let source = lower.expr(&selection.expr);
    let outer = lower.state.clone();
    let mut paths = Vec::new();
    for arm in &selection.arms {
        let test = lower.op(Operation::Test, Data::Scalar(Scalar::Bool), vec![source]);
        let mut next = split(lower, test);
        lower.bind(&arm.pat, source);
        if let Some((_, guard)) = &arm.guard {
            let test = lower.expr(guard);
            let fallback = split(lower, test);
            let yes = lower.state.clone();
            join(
                lower,
                outer.clone(),
                vec![
                    Path {
                        state: next,
                        value: lower.unit,
                    },
                    Path {
                        state: fallback,
                        value: lower.unit,
                    },
                ],
            );
            next = std::mem::replace(&mut lower.state, yes);
        }
        let result = lower.expr(&arm.body);
        paths.push(Path::at(lower, result));
        lower.state = next;
    }
    lower.close(End::Unreachable);
    join(lower, outer, paths)
}

pub(super) fn repeat(
    lower: &mut Lower<'_>,
    label: Option<&syn::Label>,
    repeat: Repeat<'_>,
    body: &syn::Block,
) -> Id {
    let header = lower.graph.label();
    let exit = lower.graph.label();
    let mut outer = lower.state.clone();
    outer.site = exit;
    lower.close(End::Jump(header));
    lower.state.site = header;
    let mut merges = BTreeMap::new();
    for key in &outer.writable {
        let initial = outer.versions[key];
        let ty = lower.graph.ty(initial).widened();
        let phi = lower.graph.emit(header, Kind::Merge, ty, vec![initial]);
        lower.graph.defs[phi.0].place = None;
        if let Some(name) = lower.graph.names.get(key).cloned() {
            lower.graph.names.insert(phi, name);
        }
        lower.state.versions.insert(*key, phi);
        merges.insert(*key, phi);
    }
    let depth = lower.cycles.len();
    lower.cycles.push(Cycle {
        label: label.map(|l| l.name.ident.clone()),
        header,
        merges,
        exits: Vec::new(),
        exit,
    });
    let test = match repeat {
        Repeat::While(condition) => Some(lower.expr(condition)),
        Repeat::For(_, items) => {
            Some(lower.op(Operation::Test, Data::Scalar(Scalar::Bool), vec![items]))
        }
        Repeat::Forever => None,
    };
    if let Some(test) = test {
        let yes = lower.graph.label();
        lower.close(End::Branch {
            test,
            yes,
            no: exit,
        });
        let done = Path::at(lower, lower.unit);
        lower.cycles[depth].exits.push(done);
        lower.state.site = yes;
    }
    match repeat {
        Repeat::For(pat, items) => {
            let item = lower.element(items);
            lower.bind(pat, item);
        }
        Repeat::While(condition) => lower.refine(condition, Arm::Then),
        Repeat::Forever => (),
    }
    lower.block(body);
    if lower.open() {
        back(lower, depth);
    }
    let cycle = lower.cycles.pop().expect("active loop");
    finish(lower, outer, cycle.exits)
}

fn back(lower: &mut Lower<'_>, depth: usize) {
    let cycle = &lower.cycles[depth];
    for (key, phi) in &cycle.merges {
        let version = lower.state.versions[key];
        let ty = lower.graph.ty(*phi).join(lower.graph.ty(version));
        lower.graph.defs[phi.0].ty = ty;
        lower.graph.defs[phi.0].inputs.push(version);
    }
    lower.close(End::Jump(cycle.header));
}

pub(super) fn transfer(
    lower: &mut Lower<'_>,
    label: Option<&syn::Lifetime>,
    value: Option<Id>,
) -> Id {
    let depth = lower
        .cycles
        .iter()
        .rposition(|c| label.is_none_or(|l| c.label.as_ref() == Some(&l.ident)));
    match (depth, value) {
        (Some(depth), None) => back(lower, depth),
        (Some(depth), Some(value)) => {
            let path = Path::at(lower, value);
            lower.cycles[depth].exits.push(path);
            lower.close(End::Jump(lower.cycles[depth].exit));
        }
        _ => {
            lower.opaque("nonlocal control transfer");
            lower.close(End::Unreachable);
        }
    }
    lower.unit
}
