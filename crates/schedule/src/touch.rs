use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub buffer: usize,
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn overlaps(self, other: Self) -> bool {
        self.buffer == other.buffer && self.start < other.end && other.start < self.end
    }

    pub fn covers(self, other: Self) -> bool {
        self.buffer == other.buffer && self.start <= other.start && other.end <= self.end
    }

    fn words(self) -> usize {
        (self.end - self.start) / size_of::<u32>()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Constant {
    pub word: u32,
    pub value: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Constants(Arc<[Constant]>);

impl FromIterator<Constant> for Constants {
    fn from_iter<I: IntoIterator<Item = Constant>>(constants: I) -> Self {
        Self(constants.into_iter().collect())
    }
}

impl Constants {
    pub fn iter(&self) -> impl Iterator<Item = Constant> + '_ {
        self.0.iter().copied()
    }

    pub fn agrees(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || self.iter().all(|constant| {
                other
                    .iter()
                    .filter(|known| known.word == constant.word)
                    .all(|known| known.value == constant.value)
            })
    }

    pub fn union(&self, other: &Self) -> Self {
        let added = other
            .iter()
            .filter(|constant| self.iter().all(|known| known.word != constant.word))
            .collect::<Vec<_>>();
        match added.is_empty() {
            true => self.clone(),
            false => self.iter().chain(added).collect(),
        }
    }

    fn fits(&self, span: Span) -> bool {
        self.iter()
            .all(|constant| (constant.word as usize) < span.words())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConstantBuffers(BTreeMap<usize, Constants>);

impl FromIterator<(usize, Constants)> for ConstantBuffers {
    fn from_iter<I: IntoIterator<Item = (usize, Constants)>>(buffers: I) -> Self {
        Self(buffers.into_iter().collect())
    }
}

impl ConstantBuffers {
    pub fn write(&self, buffer: usize, span: Span) -> Touch {
        self.0.get(&buffer).map_or(Touch::write(span), |constants| {
            Touch::settle(span, constants.clone())
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Usage {
    Read,
    Write,
    Settle(Constants),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Touch {
    pub span: Span,
    pub usage: Usage,
}

impl Touch {
    pub fn read(span: Span) -> Self {
        Self {
            span,
            usage: Usage::Read,
        }
    }

    pub fn write(span: Span) -> Self {
        Self {
            span,
            usage: Usage::Write,
        }
    }

    pub fn settle(span: Span, constants: Constants) -> Self {
        let usage = match constants.fits(span) {
            true => Usage::Settle(constants),
            false => Usage::Write,
        };
        Self { span, usage }
    }

    pub fn conflicts(&self, later: &Self) -> bool {
        self.span.overlaps(later.span)
            && match (&self.usage, &later.usage) {
                (Usage::Read, Usage::Read) => false,
                (Usage::Settle(first), Usage::Settle(second)) => {
                    self.span != later.span || !first.agrees(second)
                }
                _ => true,
            }
    }
}
