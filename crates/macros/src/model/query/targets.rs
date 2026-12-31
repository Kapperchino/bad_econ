use std::collections::{BTreeMap, BTreeSet};
use syn::{Block, Expr, Ident, Pat, Path, Stmt, UseTree, parse_quote};

#[derive(Default)]
pub(in crate::model) struct Imports(BTreeSet<Ident>);

impl Imports {
    pub fn add(&mut self, item: &UseTree) {
        match item {
            UseTree::Path(path) => self.add(&path.tree),
            UseTree::Group(group) => group.items.iter().for_each(|item| self.add(item)),
            UseTree::Name(name) => {
                self.0.insert(name.ident.clone());
            }
            UseTree::Rename(rename) => {
                self.0.insert(rename.rename.clone());
            }
            UseTree::Glob(_) => (),
        }
    }

    pub fn delegate(&self, block: &mut Block) -> Option<Vec<Path>> {
        let mut targets = Targets {
            imports: self,
            locals: BTreeMap::new(),
            calls: Vec::new(),
        };
        let (last, prefix) = block.stmts.split_last_mut()?;
        for statement in prefix {
            let Stmt::Local(local) = statement else { None? };
            let Pat::Ident(binding) = &local.pat else {
                None?
            };
            let value = &*local.init.as_ref()?.expr;
            (binding.mutability.is_none() && binding.subpat.is_none()).then_some(())?;
            targets.read(value)?;
            let ty = match value {
                Expr::Struct(record) => Some(record.path.clone()),
                _ => None,
            };
            targets.locals.insert(binding.ident.clone(), ty);
        }
        let Stmt::Expr(Expr::Assign(assignment), _) = last else {
            None?
        };
        let target = &assignment.left;
        super::super::rule::own(target)?;
        let source = &assignment.right;
        targets.read(source)?;
        (!targets.calls.is_empty()).then_some(())?;
        *last = parse_quote!({
            let __computed = #source;
            if __query_group.leader() {
                #target = __computed;
            }
        });
        Some(targets.calls)
    }
}

struct Targets<'a> {
    imports: &'a Imports,
    locals: BTreeMap<Ident, Option<Path>>,
    calls: Vec<Path>,
}

impl Targets<'_> {
    fn add(&mut self, path: Path) {
        if !self.calls.contains(&path) {
            self.calls.push(path);
        }
    }

    fn read(&mut self, value: &Expr) -> Option<()> {
        match value {
            Expr::Field(_) if super::super::rule::own(value).is_some() => (),
            Expr::Lit(_) => (),
            Expr::Path(p) if self.locals.contains_key(p.path.get_ident()?) => (),
            Expr::Paren(p) => self.read(&p.expr)?,
            Expr::Cast(c) => self.read(&c.expr)?,
            Expr::Unary(u) => self.read(&u.expr)?,
            Expr::Binary(b)
                if !super::assignment(&b.op)
                    && !matches!(b.op, syn::BinOp::And(_) | syn::BinOp::Or(_)) =>
            {
                self.read(&b.left)?;
                self.read(&b.right)?;
            }
            Expr::Struct(s) if s.rest.is_none() => {
                for field in &s.fields {
                    self.read(&field.expr)?;
                }
            }
            Expr::Call(call)
                if let Expr::Path(p) = &*call.func
                    && p.qself.is_none() =>
            {
                let path = &p.path;
                let name = &path.segments.last()?.ident;
                let imported = self.imports.0.contains(name) && !self.locals.contains_key(name);
                (path.segments.len() > 1 || imported).then_some(())?;
                (name.to_string().starts_with(char::is_lowercase)
                    && path.segments.iter().all(|s| s.arguments.is_empty()))
                .then_some(())?;
                for arg in &call.args {
                    self.read(arg)?;
                }
                self.add(path.clone());
            }
            Expr::MethodCall(method) if method.turbofish.is_none() => {
                let name = &method.method;
                match &*method.receiver {
                    Expr::Path(p) if p.path.is_ident("self") && name == "index" => (),
                    receiver => {
                        let ty = match receiver {
                            Expr::Struct(record) => &record.path,
                            Expr::Path(p) => self.locals.get(p.path.get_ident()?)?.as_ref()?,
                            _ => None?,
                        };
                        let path = parse_quote!(#ty::#name);
                        self.read(receiver)?;
                        self.add(path);
                    }
                }
                for arg in &method.args {
                    self.read(arg)?;
                }
            }
            _ => None?,
        }
        Some(())
    }
}
