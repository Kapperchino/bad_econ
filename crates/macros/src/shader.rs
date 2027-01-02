use crate::{
    columns::{argument, type_name},
    syntax::{comptime, marked, named_fields},
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    BinOp, Error, Expr, FnArg, Ident, ImplItem, Item, ItemFn, ItemStruct, Lit, Result, ReturnType,
    parse_quote, parse2,
    visit_mut::{self, VisitMut},
};

pub fn input(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let name = &item.ident;
    let fields = named_fields(&item, "shader arguments need named fields")?;
    let layout = format_ident!("{name}Shader");
    let visibility = &item.vis;
    let mut declarations = Vec::new();
    let mut bindings = Vec::new();
    for field in fields {
        let id = &field.ident;
        let ty = &field.ty;
        if comptime(field) {
            declarations.push(quote!(#id: #ty));
            bindings.push(quote!(#id: input.#id));
        } else {
            declarations
                .push(quote!(#id: <#ty as bad_econ_compute::system::shader::ShaderInput>::Fields));
            bindings.push(quote!(#id: <#ty as bad_econ_compute::system::shader::ShaderInput>::bind(&mut input.#id, frame)?));
        }
    }
    Ok(quote! {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        #visibility struct #layout {
            #(#declarations,)*
        }

        impl bad_econ_compute::system::shader::ShaderInput for #name {
            type Fields = #layout;

            fn bind(
                input: &mut Self::RuntimeArg,
                frame: &mut bad_econ_compute::system::FrameContents,
            ) -> Option<#layout> {
                Some(#layout { #(#bindings,)* })
            }
        }
    })
}

pub fn kernel(item: &ItemFn) -> Result<TokenStream> {
    let name = &item.sig.ident;
    let args = item.sig.inputs.iter().collect::<Vec<_>>();
    match args.as_slice() {
        [FnArg::Typed(config), FnArg::Typed(members)]
            if argument(&config.ty, "Config").is_some()
                && type_name(&members.ty) == "Members"
                && item.sig.generics.params.is_empty() =>
        {
            let ty = argument(&config.ty, "Config").unwrap();
            let input = &config.pat;
            let members = &members.pat;
            let mut block = item.block.clone();
            Lower.visit_block_mut(&mut block);
            Ok(quote! {
                #[allow(unused_mut)]
                fn shader(
                    input: &mut bad_econ_compute::system::Input<Self>,
                    width: u32,
                ) -> Option<bad_econ_compute::system::shader::Prepared> {
                    use bad_econ_compute::system::shader::Shaders;
                    static SHADERS: Shaders<#ty> = Shaders::new();
                    SHADERS.prepare(stringify!(#name), width, input, |__code, #input| {
                        let #members = __code.members();
                        #block
                    })
                }
            })
        }
        _ => Err(Error::new_spanned(
            &item.sig,
            "a shader needs a concrete Config followed by Members",
        )),
    }
}

pub fn methods(item: &mut Item) -> Result<TokenStream> {
    match item {
        Item::Impl(implementation) if marked(&implementation.attrs, "shader") => {
            implementation
                .attrs
                .retain(|a| !a.path().is_ident("shader"));
            let mut methods = implementation.clone();
            let layout = format_ident!("{}Shader", type_name(&methods.self_ty));
            *methods.self_ty = parse_quote!(#layout);
            methods
                .items
                .iter_mut()
                .filter_map(|item| match item {
                    ImplItem::Fn(method) => Some(method),
                    _ => None,
                })
                .try_for_each(lower_method)?;
            Ok(quote!(#methods))
        }
        _ => Ok(TokenStream::new()),
    }
}

fn lower_method(method: &mut syn::ImplItemFn) -> Result<()> {
    let signature = &mut method.sig;
    signature
        .receiver()
        .filter(|receiver| receiver.reference.is_some())
        .ok_or_else(|| Error::new_spanned(&signature, "a shader method borrows its receiver"))?;
    for arg in &mut signature.inputs {
        match arg {
            FnArg::Receiver(_) => {}
            FnArg::Typed(typed) if type_name(&typed.ty) == "u32" => {
                *typed.ty = parse_quote!(impl bad_econ_compute::system::shader::Operand);
            }
            _ => Err(Error::new_spanned(arg, "shader helper parameters are u32"))?,
        }
    }
    signature.inputs.insert(
        1,
        parse_quote!(__code: &bad_econ_compute::system::shader::Builder),
    );
    match &mut signature.output {
        ReturnType::Default => {}
        ReturnType::Type(_, ty) if matches!(type_name(ty).as_str(), "u32" | "bool") => {
            **ty = parse_quote!(bad_econ_compute::system::shader::Value);
        }
        result => Err(Error::new_spanned(
            result,
            "shader helpers return a word or condition",
        ))?,
    }
    Lower.visit_block_mut(&mut method.block);
    Ok(())
}

struct Lower;

impl Lower {
    fn operator(op: &BinOp) -> Result<Ident> {
        let name = match op {
            BinOp::Add(_) => "Add",
            BinOp::Sub(_) => "Subtract",
            BinOp::Mul(_) => "Multiply",
            BinOp::Div(_) => "Divide",
            BinOp::Rem(_) => "Modulo",
            BinOp::And(_) => "LogicalAnd",
            BinOp::Or(_) => "LogicalOr",
            BinOp::BitXor(_) => "ExclusiveOr",
            BinOp::BitAnd(_) => "And",
            BinOp::BitOr(_) => "InclusiveOr",
            BinOp::Shl(_) => "ShiftLeft",
            BinOp::Shr(_) => "ShiftRight",
            BinOp::Eq(_) => "Equal",
            BinOp::Lt(_) => "Less",
            BinOp::Le(_) => "LessEqual",
            BinOp::Ne(_) => "NotEqual",
            BinOp::Ge(_) => "GreaterEqual",
            BinOp::Gt(_) => "Greater",
            _ => Err(Error::new_spanned(
                op,
                "shader assignments need an explicit store",
            ))?,
        };
        Ok(format_ident!("{name}"))
    }
}

impl VisitMut for Lower {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Const(value) => {
                if let [syn::Stmt::Expr(fixed, None)] = value.block.stmts.as_slice() {
                    *expr = fixed.clone();
                }
            }
            Expr::Macro(value) if value.mac.path.is_ident("comptime") => {
                let tokens = &value.mac.tokens;
                *expr = parse_quote!(#tokens);
            }
            _ => {
                visit_mut::visit_expr_mut(self, expr);
                match expr {
                    Expr::Paren(inner) => *expr = *inner.expr.clone(),
                    Expr::Binary(binary) => {
                        let left = &binary.left;
                        let right = &binary.right;
                        *expr = match Self::operator(&binary.op) {
                            Ok(op) => {
                                parse_quote!(__code.binary(bad_econ_compute::system::shader::BinaryOperator::#op, #left, #right))
                            }
                            Err(error) => Expr::Verbatim(error.into_compile_error()),
                        };
                    }
                    Expr::If(branch) => {
                        let test = &branch.cond;
                        let yes = &branch.then_branch;
                        let no = branch.else_branch.as_ref().map(|(_, value)| quote!(#value));
                        *expr = parse_quote!({ __code.branch(#test, || #yes, || { #no }); });
                    }
                    Expr::MethodCall(call) => call.args.insert(0, parse_quote!(__code)),
                    Expr::Call(call) => {
                        if let Expr::Path(path) = call.func.as_ref()
                            && let Some(name) = path.path.get_ident()
                        {
                            let args = &call.args;
                            *expr = parse_quote!(__code.#name(#args));
                        }
                    }
                    Expr::Cast(cast) if type_name(&cast.ty) == "u32" => {
                        let value = &cast.expr;
                        *expr = parse_quote!(__code.flag(#value));
                    }
                    Expr::Lit(value) if matches!(&value.lit, Lit::Bool(_)) => {
                        *expr = match &value.lit {
                            Lit::Bool(value) if value.value => parse_quote!(__code.truth()),
                            _ => parse_quote!(__code.falsity()),
                        };
                    }
                    _ => {}
                }
            }
        }
    }
}
