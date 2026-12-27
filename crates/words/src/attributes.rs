use std::{cmp::Reverse, fmt::Debug, hash::Hash, ops::RangeInclusive};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tie {
    Strict,
    Loose,
    Fine,
}

pub trait Attribute: Copy + Debug + Ord + Hash + 'static {
    type Values: Copy + Debug + Ord + Hash + AsRef<[u64]>;
    const ALL: &'static [Self];

    fn tie(self) -> Tie;
    fn values(value: impl FnMut(Self) -> u64) -> Self::Values;

    fn strict() -> usize {
        Self::ALL
            .iter()
            .filter(|attribute| attribute.tie() == Tie::Strict)
            .count()
    }
}

pub const fn from_strict_to_fine(ties: &[Tie]) -> bool {
    match ties {
        [first, rest @ ..] => match rest {
            [next, ..] => *first as u32 <= *next as u32 && from_strict_to_fine(rest),
            [] => true,
        },
        [] => true,
    }
}

#[macro_export]
macro_rules! attributes {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($variant:ident: $tie:ident),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        $vis enum $name {
            $($variant),+
        }

        impl $name {
            pub const ALL: [Self; [$($name::$variant),+].len()] = [$($name::$variant),+];
        }

        const _: () = assert!(
            $crate::attributes::from_strict_to_fine(&[$($crate::attributes::Tie::$tie),+]),
            "list strict attributes first, then loose ones, then fine ones"
        );

        impl $crate::attributes::Attribute for $name {
            type Values = [u64; $name::ALL.len()];
            const ALL: &'static [Self] = &$name::ALL;

            fn tie(self) -> $crate::attributes::Tie {
                match self {
                    $(Self::$variant => $crate::attributes::Tie::$tie),+
                }
            }

            fn values(value: impl FnMut(Self) -> u64) -> Self::Values {
                $name::ALL.map(value)
            }
        }
    };
}

pub use crate::attributes;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Traits<A: Attribute>(A::Values);

impl<A: Attribute> Traits<A> {
    pub fn of(value: impl FnMut(A) -> u64) -> Self {
        Self(A::values(value))
    }

    pub fn value(&self, attribute: A) -> u64 {
        A::ALL
            .iter()
            .zip(self.0.as_ref())
            .find(|&(held, _)| *held == attribute)
            .map_or(0, |(_, &value)| value)
    }

    fn in_common(&self, other: &Self) -> usize {
        self.0
            .as_ref()
            .iter()
            .zip(other.0.as_ref())
            .take_while(|(own, others)| own == others)
            .count()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Member<A: Attribute> {
    pub traits: Traits<A>,
    pub order: u32,
    pub count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Division {
    Alike(usize),
    Evenly(usize),
}

impl Division {
    fn next<A: Attribute>(members: &[Member<A>], attributes: usize, target: usize) -> Self {
        match attributes == A::ALL.len() {
            true => Self::Evenly(smallest_share(members, target)),
            false => Self::Alike(attributes + 1),
        }
    }

    fn parts<A: Attribute>(self, group: &[Member<A>]) -> usize {
        match self {
            Self::Alike(attributes) => alike(group, attributes).count(),
            Self::Evenly(share) => group.len().div_ceil(share),
        }
    }

    fn divide<A: Attribute>(self, group: &[Member<A>]) -> Vec<&[Member<A>]> {
        match self {
            Self::Alike(attributes) => alike(group, attributes).collect(),
            Self::Evenly(share) => group.chunks(share).collect(),
        }
    }
}

fn alike<A: Attribute>(
    members: &[Member<A>],
    attributes: usize,
) -> impl Iterator<Item = &[Member<A>]> {
    members.chunk_by(move |one, next| one.traits.in_common(&next.traits) >= attributes)
}

fn smallest_share<A: Attribute>(members: &[Member<A>], target: usize) -> usize {
    let sizes = alike(members, A::ALL.len())
        .map(<[_]>::len)
        .collect::<Vec<_>>();
    let largest = sizes.iter().copied().max().unwrap_or(1);
    first_fitting(1..=largest, &|share| {
        sizes.iter().map(|size| size.div_ceil(share)).sum::<usize>() <= target
    })
}

fn first_fitting(shares: RangeInclusive<usize>, fits: &impl Fn(usize) -> bool) -> usize {
    let (low, high) = shares.into_inner();
    let middle = low + (high - low) / 2;
    match (low == high, fits(middle)) {
        (true, _) => low,
        (false, true) => first_fitting(low..=middle, fits),
        (false, false) => first_fitting(middle + 1..=high, fits),
    }
}

fn finest_fit<A: Attribute>(members: &[Member<A>], target: usize) -> usize {
    let every = A::ALL.len();
    let strict = A::strict();
    let mut differences = vec![0usize; every + 1];
    members
        .windows(2)
        .for_each(|pair| differences[pair[0].traits.in_common(&pair[1].traits)] += 1);
    (strict..=every)
        .rev()
        .find(|&attributes| differences[..attributes].iter().sum::<usize>() < target)
        .unwrap_or(strict)
}

pub fn grouped<A: Attribute>(members: &mut [Member<A>], target: usize) -> Vec<&[Member<A>]> {
    members.sort_unstable();
    let members = &*members;
    let attributes = finest_fit(members, target);
    let division = Division::next(members, attributes, target);
    let groups = alike(members, attributes).collect::<Vec<_>>();
    let mut largest = groups
        .iter()
        .enumerate()
        .map(|(group, members)| {
            let count = members
                .iter()
                .map(|member| u64::from(member.count))
                .sum::<u64>();
            (Reverse(count), group)
        })
        .collect::<Vec<_>>();
    largest.sort_unstable();
    let mut divided = vec![false; groups.len()];
    largest
        .into_iter()
        .fold(target.saturating_sub(groups.len()), |room, (_, group)| {
            let added = division.parts(groups[group]) - 1;
            divided[group] = added <= room;
            match divided[group] {
                true => room - added,
                false => room,
            }
        });
    groups
        .into_iter()
        .zip(divided)
        .flat_map(|(group, divided)| match divided {
            true => division.divide(group),
            false => vec![group],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    attributes! {
        enum Sailor {
            Ship: Strict,
            Rank: Strict,
            Port: Loose,
            Years: Fine,
        }
    }

    attributes! {
        enum Speaker {
            Ship: Strict,
            Rank: Strict,
            Port: Loose,
            Language: Loose,
            Years: Fine,
        }
    }

    fn crew<A: Attribute>(value: impl Fn(A, u64) -> u64) -> Vec<Member<A>> {
        (0..1000u32)
            .map(|order| Member {
                traits: Traits::of(|attribute| value(attribute, u64::from(order))),
                order,
                count: 1,
            })
            .collect()
    }

    fn sailors() -> Vec<Member<Sailor>> {
        crew(|attribute, order| match attribute {
            Sailor::Ship => u64::from(order % 3 == 0),
            Sailor::Rank => order % 7,
            Sailor::Port => order % 5,
            Sailor::Years => order % 50,
        })
    }

    fn speakers(languages: u64) -> Vec<Member<Speaker>> {
        crew(|attribute, order| match attribute {
            Speaker::Ship => u64::from(order % 3 == 0),
            Speaker::Rank => order % 7,
            Speaker::Port => order % 5,
            Speaker::Language => order % languages,
            Speaker::Years => order % 50,
        })
    }

    fn orders<A: Attribute>(mut members: Vec<Member<A>>, target: usize) -> Vec<Vec<u32>> {
        grouped(&mut members, target)
            .into_iter()
            .map(|group| group.iter().map(|member| member.order).collect())
            .collect()
    }

    #[test]
    fn a_larger_target_divides_members_more_finely_and_is_never_exceeded() {
        let counts = [14, 60, 105, 400, 999, 1000, 5000].map(|target| {
            let groups = orders(sailors(), target);
            assert!(groups.len() <= target);
            assert_eq!(groups.iter().map(Vec::len).sum::<usize>(), 1000);
            groups.len()
        });
        assert!(counts.is_sorted());
        assert_eq!(counts[0], 14);
        assert_eq!(counts[5..], [1000, 1000]);
        assert!(counts[3] > 380);
    }

    #[test]
    fn members_who_differ_strictly_never_share_a_group() {
        assert_eq!(Sailor::strict(), 2);
        let mut members = sailors();
        grouped(&mut members, 1)
            .into_iter()
            .for_each(|group| assert_eq!(alike(group, Sailor::strict()).count(), 1));
    }

    #[test]
    fn the_order_members_are_listed_in_changes_nothing() {
        let reversed = sailors().into_iter().rev().collect();
        assert_eq!(orders(sailors(), 137), orders(reversed, 137));
    }

    #[test]
    fn a_new_attribute_divides_only_members_who_differ_in_it() {
        [14, 60, 200, 1000].into_iter().for_each(|target| {
            assert_eq!(orders(sailors(), target), orders(speakers(1), target));
        });
        let mut members = speakers(2);
        grouped(&mut members, 210)
            .into_iter()
            .for_each(|group| assert_eq!(alike(group, Speaker::Language as usize + 1).count(), 1));
    }
}
