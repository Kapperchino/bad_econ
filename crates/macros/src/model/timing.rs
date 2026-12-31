use crate::syntax::setting;
use proc_macro2::TokenStream;
use quote::quote;
use syn::{Attribute, Block, Error, Ident, LitInt, Result, Token, parse::ParseStream, parse_quote};

pub(super) enum Timing {
    Daily,
    At(u32),
    Every { interval: u32, start: u32 },
    When(Ident),
}

impl Timing {
    pub fn parse(attrs: &[Attribute]) -> Result<Self> {
        match attrs {
            [] => Ok(Self::Daily),
            [attr] if attr.path().is_ident("at") => {
                Ok(Self::At(attr.parse_args::<LitInt>()?.base10_parse()?))
            }
            [attr] if attr.path().is_ident("when") => attr.parse_args().map(Self::When),
            [attr] if attr.path().is_ident("every") => {
                attr.parse_args_with(|input: ParseStream| {
                    let days: LitInt = input.parse()?;
                    let interval = days.base10_parse()?;
                    let start = match input.is_empty() {
                        true => 0,
                        false => {
                            input.parse::<Token![,]>()?;
                            setting::<LitInt>(input, "starting")?.base10_parse()?
                        }
                    };
                    match interval {
                        0 => Err(Error::new_spanned(days, "the interval must be positive")),
                        _ => Ok(Self::Every { interval, start }),
                    }
                })
            }
            [first, ..] => Err(Error::new_spanned(
                first,
                "use one of #[at(day)], #[every(interval, starting = day)] or #[when(timer)]",
            )),
        }
    }

    pub fn apply(&self, model: &super::Model, owner: &Ident, body: &mut Block) -> Result<()> {
        if let Self::When(timer) = self {
            *body = match model.queue(owner, timer) {
                Some(queue) => queue.consume(body),
                None => {
                    let timer = model.timer(owner, timer)?;
                    parse_quote!({
                        if self.#timer != 0 && self.#timer <= self.day() + 1 {
                            self.#timer.cancel();
                            #body
                        }
                    })
                }
            };
        }
        Ok(())
    }

    pub fn cadence(&self) -> Option<TokenStream> {
        match self {
            Self::Daily | Self::When(_) => None,
            Self::At(day) => Some(quote!(Cadence::At(#day))),
            Self::Every { interval, start: 0 } => Some(quote!(Cadence::EveryDays(#interval))),
            Self::Every { interval, start } => {
                Some(quote!(Cadence::Starting { day: #start, interval: #interval }))
            }
        }
    }
}
