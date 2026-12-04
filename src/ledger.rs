use crate::arithmetic::add;
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, mem::offset_of};

pub const MAX_LEGS: usize = 16;
pub const LEG_WORDS: usize = size_of::<LegLayout>() / size_of::<u32>();
pub const EMPTY: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TickLayout {
    low: u32,
    high: u32,
}
impl TickLayout {
    pub const LOW: usize = offset_of!(Self, low) / size_of::<u32>();
    pub const HIGH: usize = offset_of!(Self, high) / size_of::<u32>();
}
impl From<u64> for TickLayout {
    fn from(value: u64) -> Self {
        Self {
            low: value as u32,
            high: (value >> u32::BITS) as u32,
        }
    }
}
impl From<TickLayout> for u64 {
    fn from(value: TickLayout) -> Self {
        Self::from(value.low) | (Self::from(value.high) << u32::BITS)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LegLayout {
    coordinate: u32,
    debit: TickLayout,
    credit: TickLayout,
    authorization: u32,
    guard: TickLayout,
}
impl LegLayout {
    pub const COORDINATE: usize = offset_of!(Self, coordinate) / size_of::<u32>();
    pub const DEBIT_LOW: usize = offset_of!(Self, debit.low) / size_of::<u32>();
    pub const DEBIT_HIGH: usize = offset_of!(Self, debit.high) / size_of::<u32>();
    pub const CREDIT_LOW: usize = offset_of!(Self, credit.low) / size_of::<u32>();
    pub const CREDIT_HIGH: usize = offset_of!(Self, credit.high) / size_of::<u32>();
    pub const AUTHORIZATION: usize = offset_of!(Self, authorization) / size_of::<u32>();
    pub const GUARD_LOW: usize = offset_of!(Self, guard.low) / size_of::<u32>();
    pub const GUARD_HIGH: usize = offset_of!(Self, guard.high) / size_of::<u32>();

    fn new(leg: &Leg) -> Self {
        let authorization = EncodedAuthorization::from(leg.authorization);
        Self {
            coordinate: leg.coordinate.0,
            debit: leg.debit.into(),
            credit: leg.credit.into(),
            authorization: authorization.flags.bits(),
            guard: authorization.guard.into(),
        }
    }

    fn empty() -> Self {
        Self {
            coordinate: EMPTY,
            ..Self::zeroed()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Coordinate(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Authorization {
    Any,
    Equal(u64),
    AtLeast(u64),
}

impl Authorization {
    fn admits(self, value: u64) -> bool {
        match self {
            Self::Any => true,
            Self::Equal(guard) => value == guard,
            Self::AtLeast(guard) => value >= guard,
        }
    }
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct AuthorizationFlags: u32 {
        const EQUAL = 1 << 0;
        const AT_LEAST = 1 << 1;
    }
}

struct EncodedAuthorization {
    flags: AuthorizationFlags,
    guard: u64,
}
impl From<Authorization> for EncodedAuthorization {
    fn from(authorization: Authorization) -> Self {
        match authorization {
            Authorization::Any => Self {
                flags: AuthorizationFlags::empty(),
                guard: 0,
            },
            Authorization::Equal(guard) => Self {
                flags: AuthorizationFlags::EQUAL,
                guard,
            },
            Authorization::AtLeast(guard) => Self {
                flags: AuthorizationFlags::AT_LEAST,
                guard,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Leg {
    pub coordinate: Coordinate,
    pub debit: u64,
    pub credit: u64,
    pub authorization: Authorization,
}
impl Leg {
    pub fn transfer(coordinate: Coordinate, debit: u64, credit: u64) -> Self {
        Self {
            coordinate,
            debit,
            credit,
            authorization: Authorization::Any,
        }
    }
    pub fn read(coordinate: Coordinate, value: u64) -> Self {
        Self {
            coordinate,
            debit: 0,
            credit: 0,
            authorization: Authorization::Equal(value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EventKey {
    pub day: u64,
    pub phase: u32,
    pub subphase: u32,
    pub priority: u32,
    pub identity: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "BundleDefinition", rename(serialize = "BundleDefinition"))]
pub struct Bundle {
    key: EventKey,
    legs: Vec<Leg>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BundleDefinition {
    key: EventKey,
    legs: Vec<Leg>,
}

impl TryFrom<BundleDefinition> for Bundle {
    type Error = anyhow::Error;

    fn try_from(value: BundleDefinition) -> Result<Self> {
        Self::new(value.key, value.legs)
    }
}

impl Bundle {
    pub fn new(key: EventKey, legs: impl IntoIterator<Item = Leg>) -> Result<Self> {
        let grouped = legs.into_iter().try_fold(
            BTreeMap::<Coordinate, Leg>::new(),
            |mut map, leg| -> Result<_> {
                let prior =
                    map.entry(leg.coordinate)
                        .or_insert(Leg::transfer(leg.coordinate, 0, 0));
                prior.debit = add(prior.debit, leg.debit)?;
                prior.credit = add(prior.credit, leg.credit)?;
                prior.authorization = match (prior.authorization, leg.authorization) {
                    (Authorization::Any, next) | (next, Authorization::Any) => Ok(next),
                    (a, b) if a == b => Ok(a),
                    _ => Err(anyhow!("incompatible authorization predicates")),
                }?;
                Ok(map)
            },
        )?;
        match grouped.len() <= MAX_LEGS {
            true => Ok(Self {
                key,
                legs: grouped.into_values().collect(),
            }),
            false => Err(anyhow!("bundle exceeds {MAX_LEGS} coordinates")),
        }
    }
    pub fn key(&self) -> EventKey {
        self.key
    }
    pub fn legs(&self) -> &[Leg] {
        &self.legs
    }
    pub fn apply(&self, state: &mut [u64]) -> Result<Decision> {
        let proposals = self
            .legs
            .iter()
            .map(|leg| -> Result<_> {
                let value = *state
                    .get(leg.coordinate.0 as usize)
                    .context("invalid ledger coordinate")?;
                let after = value
                    .checked_sub(leg.debit)
                    .map(|remainder| add(remainder, leg.credit))
                    .transpose()?;
                Ok(after
                    .filter(|_| leg.authorization.admits(value))
                    .map(|value| Posting {
                        coordinate: leg.coordinate,
                        value,
                    }))
            })
            .collect::<Result<Vec<_>>>()?;
        let decision = match proposals.into_iter().collect::<Option<Vec<_>>>() {
            Some(postings) => {
                postings
                    .iter()
                    .for_each(|posting| state[posting.coordinate.0 as usize] = posting.value);
                Decision::Accepted
            }
            None => Decision::Rejected,
        };
        Ok(decision)
    }
    pub fn encode(&self) -> Vec<u32> {
        bytemuck::cast_slice(&self.encoded_legs()).to_vec()
    }
    pub(crate) fn encoded_legs(&self) -> [LegLayout; MAX_LEGS] {
        std::array::from_fn(|index| {
            self.legs
                .get(index)
                .map_or_else(LegLayout::empty, LegLayout::new)
        })
    }
}
struct Posting {
    coordinate: Coordinate,
    value: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decision {
    Accepted,
    Rejected,
}

#[derive(Clone, Debug)]
pub struct Schedule {
    pub frontiers: Vec<Vec<usize>>,
}

pub(crate) struct OrderedEvents<'a> {
    bundles: &'a [Bundle],
}

impl<'a> OrderedEvents<'a> {
    pub(crate) fn new(events: &'a [Bundle]) -> Result<Self> {
        match events.windows(2).all(|pair| pair[0].key < pair[1].key) {
            false => Err(anyhow!(
                "event identities must be unique and canonically ordered"
            )),
            true => Ok(Self { bundles: events }),
        }
    }
}

impl Schedule {
    pub fn new(events: &[Bundle]) -> Result<Self> {
        let events = OrderedEvents::new(events)?.bundles;
        let mut next_level = BTreeMap::new();
        let mut frontiers = Vec::new();
        for (index, event) in events.iter().enumerate() {
            let level = event
                .legs
                .iter()
                .filter_map(|leg| next_level.get(&leg.coordinate).copied())
                .max()
                .unwrap_or(0);
            if level == frontiers.len() {
                frontiers.push(Vec::new());
            }
            frontiers[level].push(index);
            next_level.extend(event.legs.iter().map(|leg| (leg.coordinate, level + 1)));
        }
        Ok(Self { frontiers })
    }
}

pub fn serial(state: &mut [u64], events: &[Bundle]) -> Result<Vec<Decision>> {
    OrderedEvents::new(events)?
        .bundles
        .iter()
        .map(|event| event.apply(state))
        .collect()
}
