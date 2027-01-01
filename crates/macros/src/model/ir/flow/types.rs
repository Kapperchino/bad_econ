use super::super::{Functions, Helper, Scalar, Symbols};
use crate::columns::{argument, path_name, type_name};
use bad_econ_ir::{Binary, Unsigned, Width};
use std::collections::{BTreeMap, BTreeSet};
use syn::{Expr, ExprMethodCall, GenericArgument, Item, Lit, Member, ReturnType, Signature, Type};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Data {
    Scalar(Scalar),
    IntegerLiteral(u64),
    Primitive(String),
    Record(String),
    Enum(String),
    Link(String),
    Reference(Box<Data>),
    Collection(Series),
    Product(Vec<Data>),
    Closure(Box<Data>),
    Unit,
    Unresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Storage {
    Array,
    Vector,
    Slice,
    Range,
    Iterator,
    Cursor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    Source,
    Sorted,
    Grouped,
    Unspecified,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Series {
    pub item: Box<Data>,
    pub storage: Storage,
    pub length: Unsigned,
    pub capacity: Option<u64>,
    pub order: Order,
}

impl Series {
    pub fn new(item: Data, storage: Storage, capacity: Option<u64>) -> Self {
        let full = Unsigned::full(Width::Word);
        let length = match (storage, capacity) {
            (Storage::Array, Some(n)) => Unsigned::literal(Width::Word, n),
            (_, Some(n)) => full.intersect(0, n),
            _ => None,
        }
        .unwrap_or(full);
        Self {
            item: Box::new(item),
            storage,
            capacity,
            length,
            order: Order::Source,
        }
    }

    pub fn range(start: &Data, end: &Data, limits: &syn::RangeLimits) -> Self {
        let mut series = Self::new(Data::word(), Storage::Range, None);
        if let (Some(a), Some(b)) = (start.integer(), end.integer()) {
            let extra = u64::from(matches!(limits, syn::RangeLimits::Closed(_)));
            let low = b.lower().saturating_add(extra).saturating_sub(a.upper());
            let high = b.upper().saturating_add(extra).saturating_sub(a.lower());
            if let Some(length) = series.length.intersect(low, high) {
                series.length = length;
            }
            if let Some(last) = b.upper().checked_sub(1 - extra)
                && let Some(range) = Unsigned::full(a.width()).intersect(a.lower(), last)
            {
                series.item = Box::new(Data::number(range));
            }
        }
        series
    }

    pub fn adapt(&self, method: &str, args: &[Data]) -> Self {
        let mut result = self.clone();
        result.storage = Storage::Iterator;
        let (mut low, mut high) = (self.length.lower(), self.length.upper());
        let arg = args.first();
        let other = arg.and_then(Data::series);
        match method {
            "iter" | "into_iter" | "copied" | "cloned" => (),
            "window_sum_by" | "window_mean_by" | "window_max_by" | "window_min_by"
            | "window_lag_by" => {
                result.item = Box::new(Data::Unresolved);
            }
            "group_by" | "partition" => {
                low = 0;
                result.order = Order::Grouped;
                result.item = Box::new(Data::Unresolved);
            }
            "scan" | "allocate" | "distribute" => {
                result.storage = Storage::Cursor;
                result.item = Box::new(Data::Unresolved);
            }
            "sort_by_key" => result.order = Order::Sorted,
            "related" => {
                low = 0;
                result.order = Order::Grouped;
            }
            "map" | "filter_map" => {
                result.item = Box::new(arg.cloned().unwrap_or(Data::Unresolved));
                if method == "filter_map" {
                    low = 0;
                }
            }
            "take" if let Some(n) = arg.and_then(Data::integer) => {
                low = low.min(n.lower());
                high = high.min(n.upper());
            }
            "skip" if let Some(n) = arg.and_then(Data::integer) => {
                low = low.saturating_sub(n.upper());
                high = high.saturating_sub(n.lower());
            }
            "filter" | "take" | "skip" | "skip_while" | "take_while" | "semi_join_by"
            | "anti_join_by" => low = 0,
            "join_by" | "join" | "left_join_by" | "full_join_by" if let Some(rhs) = other => {
                let pairs = high.saturating_mul(rhs.length.upper());
                let left = high;
                low = 0;
                high = match method {
                    "full_join_by" => pairs
                        .saturating_add(left)
                        .saturating_add(rhs.length.upper()),
                    "left_join_by" => pairs.saturating_add(left),
                    _ => pairs,
                };
                result.item = Box::new(Data::Product(vec![*self.item.clone(), *rhs.item.clone()]));
                result.order = Order::Grouped;
            }
            "zip" if let Some(rhs) = other => {
                low = low.min(rhs.length.lower());
                high = high.min(rhs.length.upper());
                result.item = Box::new(Data::Product(vec![*self.item.clone(), *rhs.item.clone()]));
            }
            "chain" if let Some(rhs) = other => {
                low = low.saturating_add(rhs.length.lower());
                high = high.saturating_add(rhs.length.upper());
                result.item = Box::new(self.item.join(&rhs.item));
            }
            "flat_map" if let Some(inner) = other => {
                low = low.saturating_mul(inner.length.lower());
                high = high.saturating_mul(inner.length.upper());
                result.item = inner.item.clone();
            }
            _ => {
                low = 0;
                high = u32::MAX.into();
                result.item = Box::new(Data::Unresolved);
                result.order = Order::Unspecified;
            }
        }
        let full = Unsigned::full(Width::Word);
        result.length = full.intersect(low, high).unwrap_or(full);
        result.capacity = None;
        result
    }

    pub fn ownership(&self) -> &'static str {
        match self.storage {
            Storage::Array | Storage::Vector => "owned",
            Storage::Slice => "borrowed",
            Storage::Iterator | Storage::Cursor => "deferred",
            Storage::Range => "generated",
        }
    }

    pub fn describe(&self) -> String {
        let cap = self
            .capacity
            .map(|n| format!(" cap {n}"))
            .unwrap_or_default();
        format!(
            "{:?}<{}> {}..={}{} {:?}",
            self.storage,
            self.item.describe(),
            self.length.lower(),
            self.length.upper(),
            cap,
            self.order
        )
    }
}

impl Data {
    pub fn number(n: Unsigned) -> Self {
        Self::Scalar(Scalar::Integer(n))
    }

    pub fn word() -> Self {
        Self::number(Unsigned::full(Width::Word))
    }

    pub fn literal(lit: &Lit) -> Self {
        match lit {
            Lit::Int(n) if n.suffix().is_empty() => n
                .base10_parse()
                .map_or(Self::Unresolved, Self::IntegerLiteral),
            Lit::Int(n) if matches!(n.suffix(), "u32" | "u64") => {
                let width = match n.suffix() {
                    "u64" => Width::Wide,
                    _ => Width::Word,
                };
                n.base10_parse()
                    .ok()
                    .and_then(|value| Unsigned::literal(width, value))
                    .map_or(Self::Unresolved, Self::number)
            }
            Lit::Bool(_) => Self::Scalar(Scalar::Bool),
            Lit::Int(n) if n.suffix() == "i32" => Self::Scalar(Scalar::Signed),
            Lit::Float(n) => {
                Self::Primitive(if n.suffix() == "f64" { "f64" } else { "f32" }.into())
            }
            _ => Self::Unresolved,
        }
    }

    pub fn integer(&self) -> Option<Unsigned> {
        match self {
            Self::Scalar(Scalar::Integer(n)) => Some(*n),
            Self::IntegerLiteral(n) => {
                Unsigned::literal(Width::Word, *n).or_else(|| Unsigned::literal(Width::Wide, *n))
            }
            _ => None,
        }
    }

    pub fn scalar(&self) -> Scalar {
        match self {
            Self::Scalar(n) => *n,
            _ => Scalar::Unknown,
        }
    }

    pub fn as_operand(&self, peer: &Self) -> Scalar {
        match self {
            Self::IntegerLiteral(n) if let Some(other) = peer.integer() => {
                Unsigned::literal(other.width(), *n).map_or(Scalar::Unknown, Scalar::Integer)
            }
            Self::IntegerLiteral(_) if matches!(peer, Self::Scalar(Scalar::Signed)) => {
                Scalar::Signed
            }
            _ => self.scalar(),
        }
    }

    pub fn series(&self) -> Option<&Series> {
        match self {
            Self::Collection(series) => Some(series),
            Self::Reference(inner) => inner.series(),
            _ => None,
        }
    }

    pub fn widened(&self) -> Self {
        match self {
            Self::Scalar(Scalar::Integer(n)) => Self::number(Unsigned::full(n.width())),
            Self::IntegerLiteral(_) => Self::Unresolved,
            Self::Product(fields) => Self::Product(fields.iter().map(Self::widened).collect()),
            Self::Reference(inner) => Self::Reference(Box::new(inner.widened())),
            Self::Collection(s) => {
                let mut series = Series::new(s.item.widened(), s.storage, s.capacity);
                series.order = Order::Unspecified;
                Self::Collection(series)
            }
            _ => self.clone(),
        }
    }

    pub fn consistent(&self) -> bool {
        match self {
            Self::Collection(series) => {
                series.capacity.is_none_or(|n| series.length.upper() <= n)
                    && series.item.consistent()
            }
            Self::Reference(inner) | Self::Closure(inner) => inner.consistent(),
            Self::Product(items) => items.iter().all(Self::consistent),
            _ => true,
        }
    }

    pub fn covers(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unresolved | Self::Scalar(Scalar::Unknown), _)
            | (_, Self::Unresolved | Self::Scalar(Scalar::Unknown)) => true,
            (Self::Product(a), Self::Product(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.covers(b))
            }
            (Self::Collection(a), Self::Collection(b)) => {
                a.storage == b.storage
                    && a.item.covers(&b.item)
                    && a.length.lower() <= b.length.lower()
                    && a.length.upper() >= b.length.upper()
            }
            _ => self.join(other) == *self,
        }
    }

    pub fn words(&self) -> usize {
        match self {
            Self::Unit => 0,
            Self::Scalar(n) if n.wide() => 2,
            Self::Primitive(name) if matches!(name.as_str(), "i64" | "f64") => 2,
            Self::Record(name) if name == "Ticks" || name == "Vec2" => 2,
            Self::Record(name) if name == "Vec3" => 3,
            Self::Product(fields) => fields.iter().map(Self::words).sum(),
            Self::Collection(series) if series.storage == Storage::Array => {
                let elements = series.capacity.unwrap_or(1).min(64) as usize;
                elements.saturating_mul(series.item.words()).min(64)
            }
            Self::Collection(_) => 2,
            _ => 1,
        }
    }

    pub fn contains_storage(&self) -> bool {
        match self {
            Self::Reference(_)
            | Self::Collection(_)
            | Self::Closure(_)
            | Self::Unresolved
            | Self::Record(_) => true,
            Self::Product(parts) => parts.iter().any(Self::contains_storage),
            _ => false,
        }
    }

    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            _ if self == other => self.clone(),
            (Self::IntegerLiteral(_), Self::Scalar(Scalar::Integer(_))) => {
                Self::Scalar(self.as_operand(other)).join(other)
            }
            (Self::Scalar(Scalar::Integer(_)), Self::IntegerLiteral(_)) => other.join(self),
            (Self::Scalar(Scalar::Integer(a)), Self::Scalar(Scalar::Integer(b))) => a
                .apply(Binary::Select, *b)
                .map_or(Self::Unresolved, Self::number),
            (Self::Collection(a), Self::Collection(b)) if a.storage == b.storage => {
                let mut result = a.clone();
                result.item = Box::new(a.item.join(&b.item));
                result.length = a
                    .length
                    .apply(Binary::Select, b.length)
                    .expect("collection lengths use words");
                if a.capacity != b.capacity {
                    result.capacity = None;
                }
                if a.order != b.order {
                    result.order = Order::Unspecified;
                }
                Self::Collection(result)
            }
            (Self::Product(a), Self::Product(b)) if a.len() == b.len() => {
                Self::Product(a.iter().zip(b).map(|(x, y)| x.join(y)).collect())
            }
            _ => Self::Unresolved,
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Self::Scalar(Scalar::Integer(n)) => format!(
                "u{} {}..={}",
                if n.width() == Width::Word { 32 } else { 64 },
                n.lower(),
                n.upper()
            ),
            Self::IntegerLiteral(n) => format!("integer {n}"),
            Self::Primitive(name) => name.clone(),
            Self::Scalar(Scalar::Signed) => "i32".into(),
            Self::Scalar(Scalar::Bool) => "bool".into(),
            Self::Scalar(Scalar::Unknown) | Self::Unresolved => "unresolved".into(),
            Self::Link(name) => format!("Ref<{name}>"),
            Self::Record(name) | Self::Enum(name) => name.clone(),
            Self::Reference(inner) => format!("&{}", inner.describe()),
            Self::Collection(series) => series.describe(),
            Self::Product(items) => format!(
                "({})",
                items
                    .iter()
                    .map(Self::describe)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::Closure(output) => format!("closure -> {}", output.describe()),
            Self::Unit => "()".into(),
        }
    }
}

#[derive(Default)]
pub(in crate::model) struct Types {
    fields: BTreeMap<String, BTreeMap<syn::Ident, Type>>,
    enums: BTreeSet<String>,
    results: BTreeMap<String, Type>,
    functions: Functions,
    helpers: BTreeMap<String, BTreeMap<syn::Ident, Helper>>,
}

impl Types {
    pub fn of(items: &[Item]) -> Self {
        let mut types = Self::default();
        for item in items {
            match item {
                Item::Struct(record) => {
                    let fields = record
                        .fields
                        .iter()
                        .filter_map(|field| Some((field.ident.clone()?, field.ty.clone())))
                        .collect();
                    types.fields.insert(record.ident.to_string(), fields);
                }
                Item::Enum(state) => {
                    types.enums.insert(state.ident.to_string());
                }
                Item::Fn(f) => types.add("", &f.sig),
                Item::Impl(imp) => {
                    for method in &imp.items {
                        if let syn::ImplItem::Fn(f) = method {
                            types.add(&type_name(&imp.self_ty), &f.sig);
                        }
                    }
                }
                _ => (),
            }
        }
        types.functions = Functions::collect(items);
        for item in items {
            if let Item::Impl(block) = item
                && block.trait_.is_none()
            {
                let owner = type_name(&block.self_ty);
                let fields = types
                    .fields
                    .get(&owner)
                    .into_iter()
                    .flatten()
                    .map(|(name, ty)| (name.clone(), Scalar::declared(ty)))
                    .collect();
                let mut symbols = Symbols::inline(fields);
                symbols.functions = types.functions.clone();
                symbols.methods(block.items.iter().filter_map(|item| match item {
                    syn::ImplItem::Fn(f)
                        if f.sig.generics.params.is_empty()
                            && f.sig.receiver().is_some_and(|r| {
                                r.reference.is_some() && r.mutability.is_none()
                            })
                            && f.attrs.iter().all(|a| a.path().is_ident("doc")) =>
                    {
                        Some(f)
                    }
                    _ => None,
                }));
                types
                    .helpers
                    .entry(owner)
                    .or_default()
                    .extend(symbols.helpers);
            }
        }
        types
    }

    pub(in crate::model) fn function(&self, path: &syn::ExprPath, arity: usize) -> Option<&Helper> {
        path.qself.is_none().then_some(())?;
        self.functions.resolve(&path.path, arity)
    }

    pub(super) fn helper(&self, base: &Data, call: &ExprMethodCall) -> Option<&Helper> {
        (matches!(&*call.receiver,Expr::Path(p) if p.path.is_ident("self"))
            && call.turbofish.is_none())
        .then_some(())?;
        let Data::Reference(inner) = base else { None? };
        let Data::Record(owner) = &**inner else { None? };
        self.helpers
            .get(owner)?
            .get(&call.method)
            .filter(|h| h.arity == call.args.len())
    }

    pub fn column(&self, owner: &syn::Ident, name: &syn::Ident) -> bool {
        self.column_type(owner, name).is_some()
    }

    pub fn column_type(&self, owner: &syn::Ident, name: &syn::Ident) -> Option<&Type> {
        self.fields.get(&owner.to_string())?.get(name)
    }

    fn add(&mut self, owner: &str, sig: &Signature) {
        if let ReturnType::Type(_, ty) = &sig.output {
            self.results
                .insert(format!("{owner}::{}", sig.ident), *ty.clone());
        }
    }

    pub(super) fn named(&self, name: String) -> Data {
        match name {
            name if self.enums.contains(&name) => Data::Enum(name),
            name if matches!(
                name.as_str(),
                "f32" | "f64" | "usize" | "u8" | "u16" | "i8" | "i16" | "i64" | "isize"
            ) =>
            {
                Data::Primitive(name)
            }
            name if !name.is_empty() => Data::Record(name),
            _ => Data::Unresolved,
        }
    }

    pub(super) fn resolve(&self, ty: &Type) -> Data {
        match ty {
            Type::Reference(r) => Data::Reference(Box::new(self.resolve(&r.elem))),
            Type::Tuple(tuple) if tuple.elems.is_empty() => Data::Unit,
            Type::Tuple(tuple) => {
                Data::Product(tuple.elems.iter().map(|ty| self.resolve(ty)).collect())
            }
            Type::Slice(slice) => {
                Data::Collection(Series::new(self.resolve(&slice.elem), Storage::Slice, None))
            }
            Type::Array(array) => {
                let cap = match &array.len {
                    Expr::Lit(l) => Data::literal(&l.lit).integer().and_then(Unsigned::constant),
                    _ => None,
                };
                Data::Collection(Series::new(self.resolve(&array.elem), Storage::Array, cap))
            }
            Type::Paren(p) => self.resolve(&p.elem),
            Type::Path(_) if let Some(target) = crate::columns::link_target(ty) => {
                Data::Link(type_name(target))
            }
            Type::Path(_) if let Some(item) = argument(ty, "Option") => {
                Data::Record(format!("Option<{}>", self.resolve(item).describe()))
            }
            Type::Path(_) if let Some(item) = argument(ty, "Vec") => {
                Data::Collection(Series::new(self.resolve(item), Storage::Vector, None))
            }
            Type::Path(_) => match Scalar::declared(ty) {
                Scalar::Unknown => self.named(type_name(ty)),
                scalar => Data::Scalar(scalar),
            },
            _ => Data::Unresolved,
        }
    }

    pub(super) fn field(&self, base: &Data, field: &Member) -> Data {
        match (base, field) {
            (Data::Reference(inner), _) => self.field(inner, field),
            (Data::Product(items), Member::Unnamed(index)) => items
                .get(index.index as usize)
                .cloned()
                .unwrap_or(Data::Unresolved),
            (Data::Record(owner), Member::Named(name)) => self
                .fields
                .get(owner)
                .and_then(|fields| fields.get(name))
                .map_or(Data::Unresolved, |ty| self.resolve(ty)),
            _ => Data::Unresolved,
        }
    }

    pub(super) fn called(&self, path: &syn::Path) -> Data {
        let name = path_name(path);
        let owner = path
            .segments
            .iter()
            .rev()
            .nth(1)
            .map(|s| s.ident.to_string())
            .unwrap_or_default();
        match self.results.get(&format!("{owner}::{name}")) {
            Some(result) => self.resolve(result),
            None if self.enums.contains(&owner) => Data::Enum(owner),
            _ => Data::Unresolved,
        }
    }

    pub(super) fn method(&self, receiver: &Data, call: &ExprMethodCall, args: &[Data]) -> Data {
        use super::super::Method;
        let name = &call.method;
        let result = call
            .turbofish
            .as_ref()
            .and_then(|t| t.args.first())
            .and_then(|arg| match arg {
                GenericArgument::Type(ty) => Some(self.resolve(ty)),
                _ => None,
            });
        let receiver = match receiver {
            Data::Reference(inner) => inner.as_ref(),
            _ => receiver,
        };
        let series = receiver.series();
        match name.to_string().as_str() {
            "sorted_by" | "distinct_by" | "top_k_by" | "bottom_k_by" if let Some(s) = series => {
                let cap = args
                    .last()
                    .and_then(Data::integer)
                    .and_then(Unsigned::constant);
                let mut output = Series::new(*s.item.clone(), Storage::Vector, cap);
                output.length = output
                    .length
                    .intersect(0, s.length.upper())
                    .unwrap_or(output.length);
                output.order = if name == "distinct_by" {
                    Order::Source
                } else {
                    Order::Sorted
                };
                Data::Collection(output)
            }
            "len" | "count" => series.map_or_else(Data::word, |s| Data::number(s.length)),
            "index" | "row" | "day" => Data::word(),
            "any" | "all" | "found" => Data::Scalar(Scalar::Bool),
            "sum" => result.unwrap_or_else(Data::word),
            "collect" => match (result, series) {
                (None, Some(source)) => {
                    let mut output = source.clone();
                    output.storage = Storage::Vector;
                    output.capacity = Some(source.length.upper());
                    Data::Collection(output)
                }
                (Some(Data::Collection(mut output)), Some(source)) => {
                    output.order = source.order;
                    output.capacity = output.capacity.or(Some(source.length.upper()));
                    output.length = source
                        .length
                        .intersect(0, output.capacity.unwrap_or(u32::MAX.into()))
                        .unwrap_or(output.length);
                    Data::Collection(output)
                }
                (Some(result), _) => result,
                _ => Data::Unresolved,
            },
            "fold" => args.first().map_or(Data::Unresolved, Data::widened),
            "at" | "next" | "reduce" | "first" | "last" | "nth" | "find" => {
                series.map_or(Data::Unresolved, |s| *s.item.clone())
            }
            "min" | "max"
                if let (Some(a), Some(b)) =
                    (receiver.integer(), args.first().and_then(Data::integer)) =>
            {
                a.apply(
                    if name == "min" {
                        Binary::Minimum
                    } else {
                        Binary::Maximum
                    },
                    b,
                )
                .map_or(Data::Unresolved, Data::number)
            }
            method
                if matches!(
                    Method::of(name),
                    Method::Source | Method::Adapter | Method::Ordered
                ) && let Some(series) = series =>
            {
                Data::Collection(series.adapt(method, args))
            }
            _ if let Data::Record(owner) = receiver
                && let Some(ty) = self.results.get(&format!("{owner}::{name}")) =>
            {
                self.resolve(ty)
            }
            _ => Data::Unresolved,
        }
    }
}
