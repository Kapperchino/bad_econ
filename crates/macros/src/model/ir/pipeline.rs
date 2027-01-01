use syn::{Expr, ExprMethodCall, Ident};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::model) enum Method {
    Source,
    Adapter,
    Ordered,
    Terminal,
    Consumer,
    Other,
}

impl Method {
    pub fn of(name: &Ident) -> Self {
        match name.to_string().as_str() {
            "iter" | "related" => Self::Source,
            "map" | "filter" | "filter_map" | "take" | "skip" | "take_while" | "skip_while"
            | "zip" | "chain" | "full_join_by" | "left_join_by" | "join" | "join_by"
            | "semi_join_by" | "anti_join_by" | "flat_map" | "sort_by_key" | "window_sum_by"
            | "window_min_by" | "window_max_by" | "window_mean_by" | "window_lag_by"
            | "group_by" | "partition" | "candidates" => Self::Adapter,
            "scan" | "allocate" | "distribute" | "or_else" => Self::Ordered,
            "count" | "sum" | "min" | "max" | "any" | "all" | "first" | "last" | "nth" | "find"
            | "min_by" | "min_by_bounded" | "max_by" | "min_by_key" | "max_by_key"
            | "sorted_by" | "top_k_by" | "bottom_k_by" | "distinct_by" => Self::Terminal,
            "next" | "for_each" | "reduce" | "fold" | "collect" => Self::Consumer,
            _ => Self::Other,
        }
    }
}

pub(in crate::model) struct Pipeline<'a> {
    pub root: &'a Expr,
    pub calls: Vec<&'a ExprMethodCall>,
}

impl<'a> Pipeline<'a> {
    pub fn read(expr: &'a Expr) -> Self {
        let mut root = expr;
        let mut calls = Vec::new();
        while let Expr::MethodCall(call) = root
            && Method::of(&call.method) != Method::Source
        {
            calls.push(call);
            root = &call.receiver;
        }
        Self { root, calls }
    }

    pub fn deferred(&self) -> bool {
        self.calls
            .iter()
            .all(|call| matches!(Method::of(&call.method), Method::Adapter | Method::Ordered))
    }

    pub fn terminal(&self) -> bool {
        self.calls.first().is_some_and(|call| {
            matches!(
                Method::of(&call.method),
                Method::Terminal | Method::Consumer
            )
        })
    }
}
