use proc_macro2::TokenStream;
use quote::{format_ident, quote, quote_spanned};
use std::collections::HashSet;
use syn::{Block, Expr, Lit, Pat, Result, Stmt, Type, UnOp, spanned::Spanned};

#[derive(Default, Clone)]
pub struct Lower {
    pub owner: Option<Type>,
    pub fixed: HashSet<String>,
    pub references: HashSet<String>,
}

fn raw(expr: &Expr) -> TokenStream {
    match expr {
        Expr::Macro(m) if m.mac.path.is_ident("comptime") => m.mac.tokens.clone(),
        Expr::Range(r) => {
            let start = r.start.as_deref().map(raw);
            let end = r.end.as_deref().map(raw);
            let limits = &r.limits;
            quote!(#start #limits #end)
        }
        Expr::Array(a) => {
            let elements = a.elems.iter().map(raw);
            quote!([#(#elements),*])
        }
        _ => quote!(#expr),
    }
}

fn builtin(name: &str) -> Option<&'static str> {
    match name {
        "GRID_SIZE" => Some("GridSize"),
        "WORKGROUP_INDEX" => Some("GroupIndex"),
        "UNIT_POS" => Some("Unit"),
        "UNIT_POS_PLANE" => Some("Lane"),
        "PLANE_DIM" => Some("PlaneWidth"),
        "PLANE_POS" => Some("PlaneIndex"),
        _ => None,
    }
}

impl Lower {
    fn fixed(&self, e: &Expr) -> bool {
        match e {
            Expr::Macro(m) => m.mac.path.is_ident("comptime"),
            Expr::MethodCall(m) => m.method == "comptime",
            Expr::Path(p) => self.fixed.contains(&quote!(#p).to_string()),
            _ => false,
        }
    }

    fn fixed_expr(&self, e: &Expr) -> TokenStream {
        match e {
            Expr::MethodCall(m) if m.method == "comptime" => {
                let text = quote!(#m).to_string();
                match text.contains("hardware_properties") {
                    true => quote!(__scope.properties().hardware),
                    false => quote!(__scope.properties()),
                }
            }
            _ => raw(e),
        }
    }

    pub fn block(&self, block: &Block) -> Result<TokenStream> {
        let mut state = self.clone();
        let mut stmts = Vec::new();
        for stmt in &block.stmts {
            let code = match stmt {
                Stmt::Local(l) => {
                    let init = l
                        .init
                        .as_ref()
                        .ok_or_else(|| syn::Error::new_spanned(l, "missing GPU initializer"))?;
                    let mut pat = &l.pat;
                    if let Pat::Type(typed) = pat {
                        pat = &typed.pat;
                    }
                    let expr = init.expr.as_ref();
                    let constant = state.fixed(expr);
                    let mut mode = quote!(Capture::Read);
                    let value = match constant {
                        true => state.fixed_expr(expr),
                        false => state.expr(expr)?,
                    };
                    if let Pat::Ident(id) = pat {
                        let key = id.ident.to_string();
                        state.fixed.remove(&key);
                        if constant {
                            state.fixed.insert(key.clone());
                        }
                        if matches!(expr,Expr::MethodCall(m) if m.method=="index") {
                            state.references.insert(key.clone());
                        }
                        if matches!(expr, Expr::Reference(_)) {
                            state.references.insert(key);
                        }
                        if id.mutability.is_some() {
                            mode = quote!(Capture::Local);
                        }
                    }
                    match pat {
                        Pat::Struct(st) => {
                            let names = st.fields.iter().map(|f| &f.member);
                            let vars = st.fields.iter().map(|f| &f.pat);
                            quote!(let __record=(#value).capture(__scope,Capture::Read);#(let #vars=__record.#names;)*)
                        }
                        Pat::Slice(_) => quote!(let #pat=#value;),
                        _ => match constant
                            || matches!(expr,Expr::MethodCall(m) if m.method=="index")
                            || matches!(expr, Expr::Reference(_))
                            || matches!(pat, Pat::Wild(_))
                        {
                            true => quote!(let #pat=#value;),
                            false => quote!(let #pat=Symbol::capture(&(#value),__scope,#mode);),
                        },
                    }
                }
                Stmt::Expr(e, semi) => {
                    let v = state.expr(e)?;
                    match semi.is_some() || !std::ptr::eq(stmt, block.stmts.last().unwrap()) {
                        true => quote!(#v;),
                        false => quote!(#v),
                    }
                }
                Stmt::Macro(m) if m.mac.path.is_ident("comptime") => {
                    let tokens = &m.mac.tokens;
                    quote!(#tokens;)
                }
                _ => quote!(#stmt),
            };
            stmts.push(code);
        }
        Ok(quote!({#(#stmts)*}))
    }

    fn arg(&self, e: &Expr) -> Result<TokenStream> {
        let arg = match e {
            Expr::Lit(l) if matches!(&l.lit,Lit::Int(n) if !n.suffix().is_empty()) => {
                quote!((#l).into())
            }
            Expr::Path(p)
                if p.path
                    .segments
                    .last()
                    .is_some_and(|i| i.ident.to_string().starts_with(char::is_uppercase))
                    && builtin(&p.path.segments.last().unwrap().ident.to_string()).is_none() =>
            {
                quote_spanned!(p.span()=>(#p).into())
            }
            e if self.fixed(e) => {
                let val = self.fixed_expr(e);
                quote!((#val).into())
            }
            Expr::Path(p) if self.references.contains(&quote!(#p).to_string()) => quote!(#p),
            Expr::Path(p) if p.path.is_ident("self") => quote!(self),
            Expr::Path(p)
                if p.path.segments.len() > 1
                    && p.path.segments.last().is_some_and(|s| {
                        s.ident.to_string().chars().any(char::is_lowercase)
                            && s.ident.to_string().starts_with(char::is_uppercase)
                    }) =>
            {
                quote!((#p).into())
            }
            Expr::Path(p)
                if p.path.segments.len() == 1
                    && p.path
                        .get_ident()
                        .is_some_and(|i| i.to_string().starts_with(char::is_lowercase)) =>
            {
                quote!(Symbol::capture(&(#p),__scope,Capture::Read))
            }
            Expr::Field(f) if self.fixed(&f.base) => quote!((#f).into()),
            Expr::Field(f) => {
                let v = self.expr(e)?;
                quote_spanned!(f.span()=>Symbol::capture(&(#v),__scope,Capture::Read))
            }
            _ => self.expr(e)?,
        };
        Ok(arg)
    }

    fn store(&self, lhs: &Expr, rhs: TokenStream) -> Result<TokenStream> {
        match lhs {
            Expr::Index(idx) => {
                let target = self.expr(&idx.expr)?;
                let at = self.expr(&idx.index)?;
                Ok(quote!({let __rhs=#rhs; (#target).write(__scope,#at,__rhs);}))
            }
            _ => {
                let target = self.expr(lhs)?;
                Ok(quote!({let __rhs=#rhs; (#target).__expand_assign_method(__scope,__rhs);}))
            }
        }
    }

    fn expr(&self, e: &Expr) -> Result<TokenStream> {
        let span = e.span();
        let v = match e {
            e if self.fixed(e) => {
                let val = self.fixed_expr(e);
                quote_spanned!(span=>(#val).into_expand(__scope))
            }
            Expr::Lit(lit) => match &lit.lit {
                Lit::Int(n) if n.suffix().is_empty() => {
                    quote_spanned!(span=>NativeExpand::integer(#n))
                }
                Lit::Float(n) if n.suffix().is_empty() => {
                    quote_spanned!(span=>NativeExpand::from(#n as f32))
                }
                _ => quote_spanned!(span=>NativeExpand::from(#lit)),
            },
            Expr::Path(p) => {
                let last = &p.path.segments.last().unwrap().ident;
                let s = last.to_string();
                match builtin(&s) {
                    Some(name) => {
                        let builtin = format_ident!("{name}");
                        quote!(__scope.builtin(KernelBuiltin::#builtin))
                    }
                    None if s.starts_with(char::is_uppercase) && s != "Self" => {
                        quote_spanned!(span=>(#p).into_expand(__scope))
                    }
                    None => quote!(#p),
                }
            }
            Expr::Field(f) => {
                let base = self.expr(&f.base)?;
                let field = &f.member;
                quote_spanned!(span=>(#base).#field)
            }
            Expr::Paren(p) => self.expr(&p.expr)?,
            Expr::Group(g) => self.expr(&g.expr)?,
            Expr::Block(b) => self.block(&b.block)?,
            Expr::Cast(c) if matches!(&*c.expr,Expr::Path(p) if p.path.segments.len()>1) => {
                quote_spanned!(span=>(#c).into_expand(__scope))
            }
            Expr::Cast(c) => {
                let val = self.expr(&c.expr)?;
                let ty = &c.ty;
                quote_spanned!(span=>(#val).cast::<#ty>(__scope))
            }
            Expr::Reference(r) => {
                let val = self.expr(&r.expr)?;
                let m = &r.mutability;
                match (&r.mutability, r.expr.as_ref()) {
                    (Some(_), Expr::MethodCall(_) | Expr::Call(_) | Expr::Struct(_)) => {
                        quote_spanned!(span=>&mut (#val).capture(__scope,Capture::Local))
                    }
                    _ => quote_spanned!(span=>& #m (#val)),
                }
            }
            Expr::Unary(u) => {
                let v = self.expr(&u.expr)?;
                match u.op {
                    UnOp::Deref(_) => quote!(*(#v)),
                    UnOp::Not(_) => quote_spanned!(span=>(#v).not(__scope)),
                    _ => quote_spanned!(span=>(#v).__expand_neg_method(__scope)),
                }
            }
            Expr::Index(i) => {
                let base = self.expr(&i.expr)?;
                let at = self.expr(&i.index)?;
                quote_spanned!(span=>(#base).read(__scope,#at))
            }
            Expr::Struct(s) => {
                let original = &s.path;
                let mut fields = Vec::new();
                for f in &s.fields {
                    let name = &f.member;
                    let value = self.arg(&f.expr)?;
                    fields.push(quote!(#name:#value));
                }
                let rest = s
                    .rest
                    .as_deref()
                    .map(|r| self.expr(r))
                    .transpose()?
                    .map(|r| quote!(..#r));
                match original.is_ident("Self") {
                    true => quote_spanned!(span=>Self{#(#fields,)* #rest}),
                    false => quote_spanned!(span=>DeviceValue::<#original>{#(#fields,)* #rest}),
                }
            }
            Expr::Assign(a) => {
                let value = self.expr(&a.right)?;
                self.store(&a.left, value)?
            }
            Expr::Binary(b) if matches!(b.op, syn::BinOp::And(_) | syn::BinOp::Or(_)) => {
                let left = self.expr(&b.left)?;
                let right = self.expr(&b.right)?;
                let condition = match b.op {
                    syn::BinOp::And(_) => quote!(__result),
                    _ => quote!(__result.not(__scope)),
                };
                quote_spanned!(span=>{
                    let mut __result=__scope.local(#left);
                    __scope.begin_if(#condition);
                    let __rhs=#right;
                    __result.__expand_assign_method(__scope,__rhs);
                    __scope.end();
                    __result.capture(__scope,Capture::Read)
                })
            }
            Expr::Binary(b) => {
                let left = self.expr(&b.left)?;
                let right = self.expr(&b.right)?;
                let op = &b.op;
                let op = quote!(#op).to_string();
                let assign = matches!(
                    op.as_str(),
                    "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
                );
                let op = match assign {
                    true => op.trim_end_matches('='),
                    false => op.as_str(),
                };
                let method = match op {
                    "+" => "add",
                    "-" => "sub",
                    "*" => "mul",
                    "/" => "div",
                    "%" => "rem",
                    "==" => "eq",
                    "!=" => "ne",
                    "<" => "lt",
                    "<=" => "le",
                    ">" => "gt",
                    ">=" => "ge",
                    "<<" => "shl",
                    ">>" => "shr",
                    "&" => "and",
                    "|" => "or",
                    "^" => "xor",
                    _ => Err(syn::Error::new_spanned(b, "unsupported GPU operator"))?,
                };
                let method = format_ident!("__expand_{method}_method");
                let result = match op {
                    "==" | "!=" => quote_spanned!(span=>(#left).#method(__scope,&(#right))),
                    _ => quote_spanned!(span=>(#left).#method(__scope,#right)),
                };
                match assign {
                    true => self.store(&b.left, result)?,
                    false => result,
                }
            }
            Expr::MethodCall(m) => {
                let receiver = self.expr(&m.receiver)?;
                let args = m
                    .args
                    .iter()
                    .map(|a| self.arg(a))
                    .collect::<Result<Vec<_>>>()?;
                let name = &m.method;
                let method = format_ident!("__expand_{name}_method");
                let generics = &m.turbofish;
                match name.to_string().as_str() {
                    "runtime" => receiver,
                    "unwrap" | "as_mut" | "as_ref" => quote!((#receiver).#name()),
                    "clone" => quote_spanned!(span=>(#receiver).capture(__scope,Capture::Read)),
                    _ => quote_spanned!(span=>(#receiver).#method #generics (__scope,#(#args),*)),
                }
            }
            Expr::Call(c) => {
                let Expr::Path(p) = &*c.func else {
                    Err(syn::Error::new_spanned(c, "expected a shader function"))?
                };
                let mut path = p.path.clone();
                let last = path.segments.pop().unwrap().into_value();
                let name = last.ident;
                let generics = last.arguments;
                let args = c
                    .args
                    .iter()
                    .map(|a| self.arg(a))
                    .collect::<Result<Vec<_>>>()?;
                let associated = path.segments.last().is_some_and(|seg| {
                    seg.ident.to_string().starts_with(char::is_uppercase)
                        || matches!(
                            seg.ident.to_string().as_str(),
                            "u32" | "f32" | "usize" | "i32" | "u64" | "i64" | "bool"
                        )
                });
                let target = match associated {
                    true if p.qself.is_some() => {
                        let mut path = p.clone();
                        let last = path.path.segments.last_mut().unwrap();
                        last.ident = format_ident!("__expand_{name}");
                        last.arguments = syn::PathArguments::None;
                        quote!(#path)
                    }
                    true if path.segments.first().is_some_and(|v| v.ident == "Self")
                        && self.owner.is_some() =>
                    {
                        let ty = self.owner.as_ref().unwrap();
                        let method = format_ident!("__expand_{name}");
                        quote!(<#ty>::#method)
                    }
                    true => {
                        let method = format_ident!("__expand_{name}");
                        quote!(#path #method)
                    }
                    false => quote!(#path #name::expand),
                };
                match name.to_string().as_str() {
                    "new_Some" | "Some" => quote!(Some(#(#args),*)),
                    "new_None" => quote!(None),
                    "min"
                    | "max"
                    | "clamp"
                    | "select"
                    | "sync_group"
                    | "sync_storage"
                    | "plane_shuffle"
                    | "plane_shuffle_xor"
                    | "plane_sum"
                    | "plane_max"
                    | "plane_min"
                    | "plane_exclusive_sum"
                    | "plane_inclusive_sum"
                    | "plane_all"
                    | "plane_any"
                        if !associated =>
                    {
                        quote_spanned!(span=>bad_econ_compute::kernel::#name(__scope,#(#args),*))
                    }
                    _ => quote_spanned!(span=>#target #generics (__scope,#(#args),*)),
                }
            }
            Expr::If(i) => {
                let mut lower = self.clone();
                if let Expr::Let(l) = &*i.cond
                    && matches!(*l.expr, Expr::Reference(_))
                    && let Pat::TupleStruct(pattern) = l.pat.as_ref()
                {
                    for elem in &pattern.elems {
                        if let Pat::Ident(id) = elem {
                            lower.references.insert(id.ident.to_string());
                        }
                    }
                }
                let yes = lower.block(&i.then_branch)?;
                let no = i
                    .else_branch
                    .as_ref()
                    .map(|(_, e)| self.expr(e))
                    .transpose()?;
                let fixed = self.fixed(&i.cond)
                    || i.attrs.iter().any(|a| a.path().is_ident("comptime"))
                    || matches!(*i.cond, Expr::Let(_));
                match fixed {
                    true => {
                        let cond = match &*i.cond {
                            Expr::Let(l) => {
                                let mut pat = l.pat.clone();
                                let expr = raw(&l.expr);
                                strip_optional(&mut pat);
                                quote!(let #pat=#expr)
                            }
                            e => raw(e),
                        };
                        let no = no.map(|e| quote!(else {#e}));
                        quote_spanned!(span=>if #cond #yes #no)
                    }
                    false => {
                        let cond = self.expr(&i.cond)?;
                        match no {
                            Some(no) => {
                                quote_spanned!(span=>{let __branch=__scope.branch(#cond);let __yes=#yes;__scope.otherwise();let __no=#no;__scope.join(__branch,__yes,__no)})
                            }
                            None => {
                                quote_spanned!(span=>{__scope.begin_if(#cond);#yes;__scope.end();})
                            }
                        }
                    }
                }
            }
            Expr::Match(m) => {
                let condition = raw(&m.expr);
                let dynamic = !self.fixed(&m.expr)
                    && !matches!(&*m.expr, Expr::Reference(_))
                    && !m.attrs.iter().any(|a| a.path().is_ident("comptime"));
                let mut result = quote!(());
                let mut arms = Vec::new();
                for arm in m.arms.iter().rev() {
                    let mut pat = arm.pat.clone();
                    strip_optional(&mut pat);
                    let mut lower = self.clone();
                    if let Pat::Struct(pattern) = &pat {
                        for field in &pattern.fields {
                            if let Pat::Ident(id) = field.pat.as_ref() {
                                lower.fixed.insert(id.ident.to_string());
                            }
                        }
                    }
                    if let Pat::TupleStruct(pattern) = &pat
                        && pattern.path.segments.last().unwrap().ident == "Some"
                    {
                        for elem in &pattern.elems {
                            if let Pat::Ident(id) = elem {
                                if matches!(*m.expr, Expr::Reference(_))
                                    || self.references.contains(&condition.to_string())
                                {
                                    lower.references.insert(id.ident.to_string());
                                }
                                if self.fixed(&m.expr) {
                                    lower.fixed.insert(id.ident.to_string());
                                }
                            }
                        }
                    }
                    if let Pat::TupleStruct(pattern) = &pat
                        && pattern.path.segments.last().unwrap().ident != "Some"
                    {
                        for elem in &pattern.elems {
                            if let Pat::Ident(id) = elem {
                                lower.fixed.insert(id.ident.to_string());
                            }
                        }
                    }
                    let body = lower.expr(&arm.body)?;
                    if dynamic {
                        if let Some((_, guard)) = &arm.guard {
                            Err(syn::Error::new_spanned(
                                guard,
                                "GPU match guards require an explicit branch",
                            ))?;
                        }
                        result = match pat {
                            Pat::Wild(_) => body.clone(),
                            _ => {
                                let test = pattern_test(&pat)?;
                                quote!({let __branch=__scope.branch(#test);let __yes=#body;__scope.otherwise();let __no=#result;__scope.join(__branch,__yes,__no)})
                            }
                        };
                    }

                    let guard = arm.guard.as_ref().map(|(_, g)| quote!(if #g));
                    arms.push(quote!(#pat #guard=>#body));
                }
                arms.reverse();
                match dynamic {
                    true => {
                        let value = self.expr(&m.expr)?;
                        quote!({let __matched=#value;#result})
                    }
                    false => quote_spanned!(span=>match #condition{#(#arms,)*}),
                }
            }
            Expr::While(w) => {
                let cond = self.expr(&w.cond)?;
                let body = self.block(&w.body)?;
                quote_spanned!(span=>{__scope.begin_loop();__scope.condition(#cond);#body;__scope.end();})
            }
            Expr::ForLoop(f) => {
                let pat = &f.pat;
                match self.fixed(&f.expr)
                    || matches!(&*f.expr,Expr::Path(p) if p.path.segments.last().unwrap().ident.to_string().starts_with(char::is_uppercase))
                    || f.attrs.iter().any(|a| a.path().is_ident("unroll"))
                {
                    true => {
                        let mut lower = self.clone();
                        lower.fixed.insert(quote!(#pat).to_string());
                        let range = raw(&f.expr);
                        let body = lower.block(&f.body)?;
                        quote_spanned!(span=>for #pat in #range #body)
                    }
                    false => {
                        let range = self.expr(&f.expr)?;
                        let body = self.block(&f.body)?;
                        quote_spanned!(span=>for_expand(__scope,#range,|__scope,#pat|#body))
                    }
                }
            }
            Expr::Range(r) => {
                let start = r.start.as_deref().map(|e| self.expr(e)).transpose()?;
                let end = r.end.as_deref().map(|e| self.expr(e)).transpose()?;
                match r.end.as_deref() {
                    Some(Expr::Lit(l)) if matches!(&l.lit,Lit::Int(n) if n.suffix().is_empty()) => {
                        quote_spanned!(span=>RangeExpand::<u32>::new(#start,#end))
                    }
                    _ => quote_spanned!(span=>RangeExpand::new(#start,#end)),
                }
            }
            Expr::Array(a) => {
                let items = a
                    .elems
                    .iter()
                    .map(|elem| self.expr(elem))
                    .collect::<Result<Vec<_>>>()?;
                quote!([#(#items),*])
            }
            Expr::Tuple(t) => {
                let args = t
                    .elems
                    .iter()
                    .map(|e| self.arg(e))
                    .collect::<Result<Vec<_>>>()?;
                quote!((#(#args,)*))
            }
            _ => Err(syn::Error::new_spanned(e, "unsupported device expression"))?,
        };
        Ok(v)
    }
}

fn strip_optional(pat: &mut Pat) {
    let path = match pat {
        Pat::TupleStruct(p) => Some(&mut p.path),
        Pat::Path(p) => Some(&mut p.path),
        _ => None,
    };
    if let Some(path) = path
        && path
            .segments
            .first()
            .is_some_and(|s| s.ident == "ComptimeOption")
    {
        *path = syn::parse_quote!(#path);
        path.segments = path.segments.iter().skip(1).cloned().collect();
    }
}

fn pattern_test(pat: &Pat) -> Result<TokenStream> {
    match pat {
        Pat::Lit(l) if matches!(&l.lit,Lit::Int(i) if i.suffix().is_empty()) => {
            Ok(quote!(__matched.__expand_eq_method(__scope,&NativeExpand::integer(#l))))
        }
        Pat::Path(_) | Pat::Lit(_) => {
            Ok(quote!(__matched.__expand_eq_method(__scope,&(#pat).into())))
        }
        Pat::Or(or) => {
            let mut tests = or.cases.iter().map(pattern_test);
            let first = tests.next().unwrap()?;
            tests.try_fold(first, |prior, next| {
                let next = next?;
                Ok(quote!((#prior).__expand_either_method(__scope,#next)))
            })
        }
        _ => Err(syn::Error::new_spanned(
            pat,
            "unsupported GPU match pattern",
        )),
    }
}
