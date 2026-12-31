use quote::format_ident;
use syn::{Expr, Ident};

pub(in crate::model) struct Cursor {
    pub position: Ident,
    pub stages: usize,
}

impl Cursor {
    pub fn state(position: &Ident, at: usize) -> Ident {
        format_ident!("{position}_{at}")
    }
}

#[derive(PartialEq, Clone)]
pub(in crate::model) enum Adapter {
    Window {
        operation: Ident,
        groups: Box<Expr>,
        width: Box<Expr>,
        key: Box<Expr>,
        amount: Box<Expr>,
    },
    Filter(Expr),
    Map(Expr),
    Take(Expr),
    Skip(Expr),
    TakeWhile(Expr),
    SkipWhile(Expr),
}

impl Adapter {
    pub fn expression(&self) -> &Expr {
        match self {
            Self::Window { amount, .. } => amount,
            Self::Filter(expr)
            | Self::Map(expr)
            | Self::Take(expr)
            | Self::Skip(expr)
            | Self::TakeWhile(expr)
            | Self::SkipWhile(expr) => expr,
        }
    }

    pub fn ordered(&self) -> bool {
        !matches!(self, Self::Map(_) | Self::Filter(_))
    }
}
