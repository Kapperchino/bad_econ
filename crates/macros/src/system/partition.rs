use super::{Form, Over, SystemArguments};
use crate::columns::{argument, path_name, type_name};
use syn::{
    Error, Expr, FnArg, Ident, ItemFn, Pat, Result, Token,
    ext::IdentExt,
    parse::{Parse, ParseStream},
    visit::{self, Visit},
};

pub(super) struct Partition {
    pub(super) row: Ident,
    key: Ident,
    error: Option<Error>,
}

impl Parse for Partition {
    fn parse(input: ParseStream) -> Result<Self> {
        let row = input.parse()?;
        input.parse::<Token![,]>()?;
        let key = input.parse()?;
        Ok(Self {
            row,
            key,
            error: None,
        })
    }
}

impl Partition {
    pub(super) fn checked(mut self, system: &SystemArguments, item: &ItemFn) -> Result<()> {
        let parameter = |name: &Ident| {
            item.sig.inputs.iter().find_map(|arg| match arg {
                FnArg::Typed(input)
                    if matches!(&*input.pat, Pat::Ident(binding)
                if binding.ident == *name && binding.subpat.is_none()
                && (name != &self.key || binding.mutability.is_none())) =>
                {
                    Some(&*input.ty)
                }
                _ => None,
            })
        };
        match (
            &system.form,
            &system.over,
            &system.per,
            &system.lanes,
            parameter(&self.row),
            parameter(&self.key),
        ) {
            (Form::Rows, Over::Table(table), Some(per), None, Some(row), Some(key))
                if type_name(row) == format!("{}Row", path_name(table))
                    && argument(key, "At") == Some(per)
                    && item
                        .sig
                        .inputs
                        .iter()
                        .filter(|arg| {
                            matches!(arg,
                                FnArg::Typed(input) if type_name(&input.ty) == type_name(row)
                            )
                        })
                        .count()
                        == 1 =>
            {
                self.visit_block(&item.block);
                self.error.map_or(Ok(()), Err)
            }
            _ => Err(Error::new_spanned(
                &item.sig,
                "partitioned writes need the system row and its immutable per-key parameter",
            )),
        }
    }
}

impl<'ast> Visit<'ast> for Partition {
    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        match &*call.receiver {
            Expr::Path(path) if path.path.is_ident(&self.row) => {
                let method = call.method.to_string();
                let write = ["set_", "add_", "sub_", "take_"]
                    .iter()
                    .any(|prefix| method.starts_with(prefix));
                let indexed = matches!(call.args.first(), Some(Expr::Path(path)) if path.path.is_ident(&self.key));
                let read = matches!(method.as_str(), "id" | "view") && call.args.is_empty();
                let owned =
                    write && indexed && (call.args.len() >= 2 || method.starts_with("take_"));
                if !(read || owned) {
                    self.error = Some(Error::new_spanned(
                        call,
                        "access this row through the current partition key",
                    ));
                }
                call.args
                    .iter()
                    .for_each(|argument| self.visit_expr(argument));
            }
            _ => visit::visit_expr_method_call(self, call),
        }
    }

    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        if path
            .path
            .get_ident()
            .is_some_and(|id| id.unraw() == self.row.unraw())
        {
            self.error = Some(Error::new_spanned(
                path,
                "a partitioned row cannot escape for an unchecked write",
            ));
        }
    }

    fn visit_pat_ident(&mut self, binding: &'ast syn::PatIdent) {
        if binding.ident.unraw() == self.key.unraw() || binding.ident.unraw() == self.row.unraw() {
            self.error = Some(Error::new_spanned(
                binding,
                "cannot rebind the row or its partition key",
            ));
        }
        visit::visit_pat_ident(self, binding);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        self.error = Some(Error::new_spanned(
            mac,
            "macros can hide writes to a partitioned row",
        ));
    }
}
