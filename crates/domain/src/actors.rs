use super::Good;
use super::codes::WordCode;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(into = "u32", try_from = "u32")]
pub enum ActorKind {
    Household,
    Firm(Good),
}

impl ActorKind {
    pub const HOUSEHOLD_WORD: u32 = 0;
    const CODES: [Self; Good::COUNT + 1] = {
        let mut codes = [Self::Household; Good::COUNT + 1];
        let mut index = 0;
        while index < Good::COUNT {
            codes[index + 1] = Self::Firm(Good::ALL[index]);
            index += 1;
        }
        codes
    };

    pub fn good(self) -> Option<Good> {
        match self {
            Self::Household => None,
            Self::Firm(good) => Some(good),
        }
    }

    pub fn is_household(self) -> bool {
        matches!(self, Self::Household)
    }

    pub fn is_firm(self) -> bool {
        matches!(self, Self::Firm(_))
    }
}

impl WordCode for ActorKind {
    const NAME: &'static str = "ActorKind";
    const ALL: &'static [Self] = &Self::CODES;

    fn word(self) -> u32 {
        match self {
            Self::Household => Self::HOUSEHOLD_WORD,
            Self::Firm(good) => good.word(),
        }
    }

    fn decode(word: u32) -> anyhow::Result<Self> {
        match word {
            Self::HOUSEHOLD_WORD => Ok(Self::Household),
            word => Good::decode(word).map(Self::Firm),
        }
    }
}

impl From<ActorKind> for u32 {
    fn from(kind: ActorKind) -> u32 {
        kind.word()
    }
}

impl TryFrom<u32> for ActorKind {
    type Error = anyhow::Error;

    fn try_from(word: u32) -> anyhow::Result<Self> {
        Self::decode(word)
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct AssignedRow(u64);

impl AssignedRow {
    pub const NONE: Self = Self(0);

    pub fn word(self) -> u64 {
        self.0
    }

    pub fn row(self) -> Option<usize> {
        self.0
            .checked_sub(1)
            .and_then(|row| usize::try_from(row).ok())
    }
}

impl From<u64> for AssignedRow {
    fn from(word: u64) -> Self {
        Self(word)
    }
}

impl From<Option<usize>> for AssignedRow {
    fn from(row: Option<usize>) -> Self {
        Self(row.map_or(0, |row| row as u64 + 1))
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Identity(pub u64);

impl std::fmt::Display for Identity {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Row(pub usize);

impl Row {
    pub fn word(self) -> u32 {
        self.0 as u32
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Position {
    pub x: u32,
    pub y: u32,
}
impl Position {
    pub fn distance(self, other: Self) -> u32 {
        self.x.abs_diff(other.x) + self.y.abs_diff(other.y)
    }

    pub(crate) fn within(self, lower: Self, upper: Self) -> bool {
        (lower.x..upper.x).contains(&self.x) && (lower.y..upper.y).contains(&self.y)
    }

    pub(crate) fn on_map(self, map_size: u32) -> bool {
        self.x < map_size && self.y < map_size
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Axis {
    Horizontal,
    Vertical,
}

impl Axis {
    pub(crate) fn between(from: Position, to: Position) -> Self {
        if from.y == to.y {
            Self::Horizontal
        } else {
            Self::Vertical
        }
    }

    pub(crate) fn coordinate(self, position: Position) -> u32 {
        match self {
            Self::Horizontal => position.x,
            Self::Vertical => position.y,
        }
    }

    pub(crate) fn position(self, coordinate: u32, through: Position) -> Position {
        match self {
            Self::Horizontal => Position {
                x: coordinate,
                y: through.y,
            },
            Self::Vertical => Position {
                x: through.x,
                y: coordinate,
            },
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            Self::Horizontal => Self::Vertical,
            Self::Vertical => Self::Horizontal,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Establishments {
    pub open: u32,
    pub closed: u32,
}

impl Establishments {
    pub const NONE: Self = Self::opened(0);
    pub const ONE: Self = Self::opened(1);

    pub const fn opened(open: u32) -> Self {
        Self { open, closed: 0 }
    }

    pub(super) fn plus(self, other: Self) -> Self {
        Self {
            open: self.open + other.open,
            closed: self.closed + other.closed,
        }
    }

    pub fn joined(self) -> Self {
        Self {
            open: self.open + 1,
            ..self
        }
    }

    pub fn halved(self) -> Self {
        let surviving = self.surviving();
        Self {
            open: surviving,
            closed: self.closed + self.open - surviving,
        }
    }

    pub fn surviving(self) -> u32 {
        self.open / 2
    }

    pub fn founded(self) -> u32 {
        self.open + self.closed
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Actor {
    pub identity: Identity,
    pub position: Position,
    pub kind: ActorKind,
    pub owner: Row,
    pub capacity: u32,
    pub establishments: Establishments,
}

impl Actor {
    pub fn typical_capacity(&self) -> u32 {
        self.capacity / self.establishments.open.max(1)
    }
}

#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct ActorRows {
    identity: Vec<Identity>,
    x: Vec<u32>,
    y: Vec<u32>,
    kind: Vec<ActorKind>,
    owner: Vec<u32>,
    capacity: Vec<u32>,
    establishments: Vec<Establishments>,
    #[serde(skip)]
    firms: usize,
    #[serde(skip)]
    first_firm: usize,
}

const STRETCH: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Nearby {
    distance: u32,
    row: usize,
}

impl ActorRows {
    #[inline]
    pub fn len(&self) -> usize {
        self.identity.len()
    }
    pub fn is_empty(&self) -> bool {
        self.identity.is_empty()
    }
    pub fn identities(&self) -> &[Identity] {
        &self.identity
    }
    pub fn row_of(&self, identity: Identity) -> Option<Row> {
        self.identity
            .binary_search(&identity)
            .ok()
            .or_else(|| self.identity.iter().position(|&id| id == identity))
            .map(Row)
    }
    pub(crate) fn assigned_identity(&self, assignment: AssignedRow) -> Option<Identity> {
        self.identity.get(assignment.row()?).copied()
    }
    #[inline]
    pub fn kind(&self, index: usize) -> ActorKind {
        self.kind[index]
    }
    #[inline]
    pub fn is_firm(&self, index: usize) -> bool {
        self.kind[index].is_firm()
    }
    pub fn clone_for_growth(&self, additions: usize) -> Self {
        fn column<T: Copy>(values: &[T], capacity: usize) -> Vec<T> {
            let mut column = Vec::with_capacity(capacity);
            column.extend_from_slice(values);
            column
        }
        let capacity = self.len() + additions;
        Self {
            identity: column(&self.identity, capacity),
            x: column(&self.x, capacity),
            y: column(&self.y, capacity),
            kind: column(&self.kind, capacity),
            owner: column(&self.owner, capacity),
            capacity: column(&self.capacity, capacity),
            establishments: column(&self.establishments, capacity),
            firms: self.firms,
            first_firm: self.first_firm,
        }
    }
    #[cfg(any(test, feature = "testing"))]
    pub fn growth_capacity(&self) -> usize {
        [
            self.identity.capacity(),
            self.x.capacity(),
            self.y.capacity(),
            self.kind.capacity(),
            self.owner.capacity(),
            self.capacity.capacity(),
            self.establishments.capacity(),
        ]
        .into_iter()
        .min()
        .unwrap_or(0)
    }
    #[cfg(any(test, feature = "testing"))]
    pub fn rental_changes(&self, current: &Self) -> Vec<usize> {
        (0..self.len().min(current.len()))
            .filter(|&index| {
                self.x[index] != current.x[index]
                    || self.y[index] != current.y[index]
                    || self.kind[index] != current.kind[index]
                    || self.owner[index] != current.owner[index]
            })
            .collect()
    }
    pub fn firms(&self) -> usize {
        self.firms
    }
    pub fn first_firm(&self) -> usize {
        self.first_firm
    }
    pub fn establishments(&self) -> Establishments {
        self.establishments[self.first_firm..]
            .iter()
            .copied()
            .fold(Establishments::NONE, Establishments::plus)
    }
    #[inline]
    pub fn position(&self, index: usize) -> Position {
        Position {
            x: self.x[index],
            y: self.y[index],
        }
    }
    pub fn nearest(&self, origin: Position, admits: impl Fn(usize) -> bool) -> Option<usize> {
        let stretches = self.x.chunks(STRETCH).zip(self.y.chunks(STRETCH));
        (0..)
            .step_by(STRETCH)
            .zip(stretches)
            .fold(None::<Nearby>, |best, (first, (x, y))| {
                let distances = || {
                    x.iter()
                        .zip(y)
                        .map(|(&x, &y)| origin.distance(Position { x, y }))
                };
                let reach = best.map_or(u32::MAX, |found| found.distance);
                match distances().min() {
                    Some(least) if least < reach => distances()
                        .zip(first..)
                        .map(|(distance, row)| Nearby { distance, row })
                        .filter(|nearby| nearby.distance < reach && admits(nearby.row))
                        .chain(best)
                        .min(),
                    _ => best,
                }
            })
            .map(|found| found.row)
    }
    pub fn at(&self, index: usize) -> Actor {
        Actor {
            identity: self.identity[index],
            position: self.position(index),
            kind: self.kind[index],
            owner: Row(self.owner[index] as usize),
            capacity: self.capacity[index],
            establishments: self.establishments[index],
        }
    }
    pub fn get(&self, index: usize) -> Option<Actor> {
        (index < self.len()).then(|| self.at(index))
    }
    pub fn set(&mut self, index: usize, actor: Actor) {
        self.firms -= usize::from(self.kind[index].is_firm());
        self.firms += usize::from(actor.kind.is_firm());
        self.identity[index] = actor.identity;
        self.x[index] = actor.position.x;
        self.y[index] = actor.position.y;
        self.kind[index] = actor.kind;
        self.owner[index] = actor.owner.word();
        self.capacity[index] = actor.capacity;
        self.establishments[index] = actor.establishments;
        self.first_firm = match (actor.kind, index.cmp(&self.first_firm)) {
            (ActorKind::Household, std::cmp::Ordering::Equal) => self.kind[index + 1..]
                .iter()
                .position(|kind| kind.is_firm())
                .map_or(self.len(), |offset| index + 1 + offset),
            (ActorKind::Household, _) => self.first_firm,
            _ => self.first_firm.min(index),
        };
    }
    pub fn extend(&mut self, actors: impl IntoIterator<Item = Actor>) {
        let start = self.len();
        let actors = actors.into_iter();
        let additional = actors.size_hint().0;
        self.identity.reserve(additional);
        self.x.reserve(additional);
        self.y.reserve(additional);
        self.kind.reserve(additional);
        self.owner.reserve(additional);
        self.capacity.reserve(additional);
        self.establishments.reserve(additional);
        for actor in actors {
            self.firms += usize::from(actor.kind.is_firm());
            self.identity.push(actor.identity);
            self.x.push(actor.position.x);
            self.y.push(actor.position.y);
            self.kind.push(actor.kind);
            self.owner.push(actor.owner.word());
            self.capacity.push(actor.capacity);
            self.establishments.push(actor.establishments);
        }
        self.first_firm = if self.first_firm < start {
            self.first_firm
        } else {
            self.kind[start..]
                .iter()
                .position(|kind| kind.is_firm())
                .map_or(self.len(), |offset| start + offset)
        };
    }
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Actor> + '_ {
        self.iter_from(0)
    }
    #[inline]
    pub fn iter_from(&self, start: usize) -> impl ExactSizeIterator<Item = Actor> + '_ {
        (start..self.len()).map(|index| self.at(index))
    }
    pub fn transfer_firm_ownership(&mut self, previous: Row, successor: Row) {
        for (owner, &kind) in self.owner[self.first_firm..]
            .iter_mut()
            .zip(&self.kind[self.first_firm..])
        {
            match (kind, *owner) {
                (ActorKind::Firm(_), current) if current == previous.word() => {
                    *owner = successor.word()
                }
                _ => (),
            }
        }
    }

    pub fn firm_indices(&self) -> impl Iterator<Item = usize> + '_ {
        let start = self.first_firm;
        self.kind[start..]
            .iter()
            .enumerate()
            .filter_map(move |(offset, kind)| kind.is_firm().then_some(start + offset))
    }
    pub(crate) fn firm_actors(&self) -> impl Iterator<Item = Actor> + '_ {
        self.firm_indices().map(|index| self.at(index))
    }
}
impl FromIterator<Actor> for ActorRows {
    fn from_iter<T: IntoIterator<Item = Actor>>(actors: T) -> Self {
        let mut rows = Self::default();
        rows.extend(actors);
        rows
    }
}
impl<'de> Deserialize<'de> for ActorRows {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Rows {
            identity: Vec<Identity>,
            x: Vec<u32>,
            y: Vec<u32>,
            kind: Vec<ActorKind>,
            owner: Vec<u32>,
            capacity: Vec<u32>,
            establishments: Vec<Establishments>,
        }
        let rows = Rows::deserialize(deserializer)?;
        [
            rows.x.len(),
            rows.y.len(),
            rows.kind.len(),
            rows.owner.len(),
            rows.capacity.len(),
            rows.establishments.len(),
        ]
        .into_iter()
        .all(|len| len == rows.identity.len())
        .then(|| Self {
            firms: rows.kind.iter().filter(|kind| kind.is_firm()).count(),
            first_firm: rows
                .kind
                .iter()
                .position(|kind| kind.is_firm())
                .unwrap_or(rows.kind.len()),
            identity: rows.identity,
            x: rows.x,
            y: rows.y,
            kind: rows.kind,
            owner: rows.owner,
            capacity: rows.capacity,
            establishments: rows.establishments,
        })
        .ok_or_else(|| serde::de::Error::custom("actor rows have different lengths"))
    }
}
