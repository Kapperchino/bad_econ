use syn::visit_mut::{self, VisitMut};

pub(super) struct References;

impl VisitMut for References {
    fn visit_expr_method_call_mut(&mut self, call: &mut syn::ExprMethodCall) {
        if call.method == "edit"
            && let Some(id) = call.args.first_mut()
        {
            *id = syn::parse_quote!((#id).as_reference());
        }
        visit_mut::visit_expr_method_call_mut(self, call);
    }
}
