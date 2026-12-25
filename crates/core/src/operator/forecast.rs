use bad_econ_compute::system::Rows;

const SPARE_ROWS: usize = 256;
const GUESSED_ROWS: usize = 1 << 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Emptiness {
    Rare,
    Usual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Listing {
    pub capacity: usize,
    pub emptiness: Emptiness,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Listed {
    pub expected: usize,
    pub room: usize,
}

impl Listed {
    pub fn exactly(count: usize) -> Self {
        Self {
            expected: count,
            room: count,
        }
    }

    pub fn rows(self) -> Rows {
        Rows::expecting(self.expected.min(self.room), self.room)
    }

    pub fn in_runs_of(self, length: usize) -> Self {
        Self {
            expected: self.expected.div_ceil(length),
            room: self.room.div_ceil(length),
        }
    }

    pub fn holds(self, count: usize) -> bool {
        count <= self.room
    }

    fn after(listing: Listing, last: usize, most: usize) -> Self {
        Self {
            expected: last,
            room: match (listing.emptiness, most) {
                (Emptiness::Usual, 0) => 0,
                _ => (most + most / 2 + SPARE_ROWS).min(listing.capacity),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Forecast {
    Unknown,
    Expected(Vec<Listed>),
}

impl Forecast {
    pub fn of(recent: &[Vec<usize>], listings: &[Listing]) -> Self {
        let capacity = listings
            .iter()
            .map(|listing| listing.capacity)
            .sum::<usize>();
        match (recent.last(), capacity) {
            (Some(last), _) => Self::Expected(
                listings
                    .iter()
                    .enumerate()
                    .map(|(list, &listing)| {
                        let most = recent.iter().map(|counts| counts[list]).max();
                        Listed::after(listing, last[list], most.unwrap_or(0))
                    })
                    .collect(),
            ),
            (None, ..=GUESSED_ROWS) => Self::Expected(
                listings
                    .iter()
                    .map(|listing| Listed::exactly(listing.capacity))
                    .collect(),
            ),
            _ => Self::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(capacity: usize, emptiness: Emptiness) -> Listing {
        Listing {
            capacity,
            emptiness,
        }
    }

    #[test]
    fn rooms_hold_half_again_the_most_rows_seen_and_never_exceed_the_capacity() {
        let listings = [
            listing(100_000, Emptiness::Rare),
            listing(300, Emptiness::Rare),
        ];
        let recent = [vec![4_000, 200], vec![3_000, 100]];
        assert_eq!(
            Forecast::of(&recent, &listings),
            Forecast::Expected(vec![
                Listed {
                    expected: 3_000,
                    room: 6_256,
                },
                Listed {
                    expected: 100,
                    room: 300,
                },
            ])
        );
    }

    #[test]
    fn only_lists_that_are_usually_empty_get_no_room() {
        let listings = [Emptiness::Rare, Emptiness::Usual].map(|kind| listing(1_600, kind));
        let Forecast::Expected(listed) = Forecast::of(&[vec![0, 0]], &listings) else {
            panic!("a forecast");
        };
        let rooms = listed.iter().map(|listed| listed.room);
        assert_eq!(rooms.collect::<Vec<_>>(), [256, 0]);
    }

    #[test]
    fn large_lists_are_guessed_once_they_have_been_seen() {
        let listings = [listing(1_005_054, Emptiness::Rare)];
        assert_eq!(
            Forecast::of(&[vec![73_085], vec![70_754]], &listings),
            Forecast::Expected(vec![Listed {
                expected: 70_754,
                room: 109_883,
            }])
        );
    }

    #[test]
    fn unseen_lists_are_counted_unless_they_are_small() {
        let small = [listing(500, Emptiness::Rare)];
        let large = [listing(500_000, Emptiness::Rare)];
        assert_eq!(
            Forecast::of(&[], &small),
            Forecast::Expected(vec![Listed::exactly(500)])
        );
        assert_eq!(Forecast::of(&[], &large), Forecast::Unknown);
    }
}
