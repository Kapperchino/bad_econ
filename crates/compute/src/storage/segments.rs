use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub first: u32,
    pub count: u32,
}

impl Segment {
    pub fn end(self) -> u32 {
        self.first + self.count
    }

    pub fn range(self) -> Range<usize> {
        self.first as usize..self.end() as usize
    }

    pub fn consecutive(counts: impl IntoIterator<Item = u32>) -> impl Iterator<Item = Self> {
        counts.into_iter().scan(0u32, |first, count| {
            let segment = Self {
                first: *first,
                count,
            };
            *first += count;
            Some(segment)
        })
    }
}

pub struct Member<E> {
    pub group: usize,
    pub entry: E,
}

pub struct Segmented<E> {
    pub segments: Vec<Segment>,
    pub entries: Vec<E>,
}

impl<E> Segmented<E> {
    pub fn new<G, I: IntoIterator<Item = E>>(
        groups: impl IntoIterator<Item = G>,
        mut entries: impl FnMut(G) -> I,
    ) -> Self {
        let groups = groups.into_iter();
        let empty = Self {
            segments: Vec::with_capacity(groups.size_hint().0),
            entries: Vec::new(),
        };
        groups.fold(empty, |mut segmented, group| {
            let first = segmented.entries.len() as u32;
            segmented.entries.extend(entries(group));
            segmented.segments.push(Segment {
                first,
                count: segmented.entries.len() as u32 - first,
            });
            segmented
        })
    }

    pub fn grouped(groups: usize, members: impl IntoIterator<Item = Member<E>>) -> Self {
        let members = members.into_iter().collect::<Vec<_>>();
        let segments = Segment::consecutive(members.iter().fold(
            vec![0u32; groups],
            |mut counts, member| {
                counts[member.group] += 1;
                counts
            },
        ))
        .collect::<Vec<_>>();
        let slots = std::iter::repeat_with(|| None)
            .take(members.len())
            .collect::<Vec<Option<E>>>();
        let cursors = segments
            .iter()
            .map(|segment| segment.first as usize)
            .collect::<Vec<_>>();
        let (_, slots) =
            members
                .into_iter()
                .fold((cursors, slots), |(mut cursors, mut slots), member| {
                    slots[cursors[member.group]] = Some(member.entry);
                    cursors[member.group] += 1;
                    (cursors, slots)
                });
        Self {
            segments,
            entries: slots.into_iter().flatten().collect(),
        }
    }

    pub fn groups(&self) -> impl Iterator<Item = &[E]> {
        self.segments
            .iter()
            .map(|segment| &self.entries[segment.range()])
    }

    pub fn offsets(&self, origin: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(origin).chain(
            self.segments
                .iter()
                .map(move |segment| origin + segment.end()),
        )
    }
}

impl Segmented<u32> {
    pub fn table_at(&self, base: usize) -> impl Iterator<Item = u32> + '_ {
        self.offsets((base + self.segments.len() + 1) as u32)
            .chain(self.entries.iter().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segmented_tables_place_offsets_before_their_entries() {
        let groups = [vec![4u32, 5], vec![], vec![6]];
        let segmented = Segmented::new(&groups, |group| group.iter().copied());
        assert_eq!(
            segmented.segments,
            [
                Segment { first: 0, count: 2 },
                Segment { first: 2, count: 0 },
                Segment { first: 2, count: 1 },
            ]
        );
        assert_eq!(segmented.offsets(0).collect::<Vec<_>>(), [0, 2, 2, 3]);
        assert_eq!(
            segmented.table_at(3).collect::<Vec<_>>(),
            [7, 9, 9, 10, 4, 5, 6]
        );
        assert_eq!(
            segmented.groups().collect::<Vec<_>>(),
            [&[4u32, 5][..], &[], &[6]]
        );
        let grouped = Segmented::grouped(
            3,
            [2usize, 0, 2, 0]
                .into_iter()
                .enumerate()
                .map(|(entry, group)| Member {
                    group,
                    entry: entry as u32,
                }),
        );
        assert_eq!(grouped.offsets(0).collect::<Vec<_>>(), [0, 2, 2, 4]);
        assert_eq!(grouped.entries, [1, 3, 0, 2]);
        assert_eq!(
            Segment::consecutive([3, 0, 2]).collect::<Vec<_>>(),
            [
                Segment { first: 0, count: 3 },
                Segment { first: 3, count: 0 },
                Segment { first: 3, count: 2 },
            ]
        );
    }
}
