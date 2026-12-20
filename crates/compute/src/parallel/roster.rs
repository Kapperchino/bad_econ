use super::search::{SortedProbe, SortedProbeExpand, partition_point};
use crate::{
    Device,
    storage::{segments::Member, tiles::Words},
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const ENTRY_WORDS: u32 = 2;

#[derive(Clone, Copy)]
pub struct Roster<'a> {
    pub words: &'a CubeTensor,
    pub offsets: usize,
    pub members: usize,
}

pub struct RosterChange<'a> {
    pub source: Roster<'a>,
    pub target: Roster<'a>,
    pub groups: usize,
    pub held: usize,
    pub leaving: Vec<Member<u32>>,
    pub joining: Vec<Member<u32>>,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Seat {
    group: u32,
    member: u32,
}

#[derive(CubeType)]
struct EntryOrder {
    entries: Words,
    seat: Seat,
}

#[cube]
impl SortedProbe for EntryOrder {
    fn precedes(&self, index: u32) -> bool {
        let entry = entry(&self.entries, index);
        entry.group < self.seat.group
            || (entry.group == self.seat.group && entry.member < self.seat.member)
    }
}

#[derive(CubeType)]
struct GroupOrder {
    offsets: Words,
    place: u32,
}

#[cube]
impl SortedProbe for GroupOrder {
    fn precedes(&self, index: u32) -> bool {
        self.offsets.get(index + 1) <= self.place
    }
}

#[derive(CubeType)]
struct MemberOrder {
    members: Words,
    member: u32,
}

#[cube]
impl SortedProbe for MemberOrder {
    fn precedes(&self, index: u32) -> bool {
        self.members.get(index) < self.member
    }
}

#[cube]
fn entry(entries: &Words, index: u32) -> Seat {
    Seat {
        group: entries.get(index * ENTRY_WORDS),
        member: entries.get(index * ENTRY_WORDS + 1),
    }
}

#[cube]
fn entries_before(entries: &Words, count: u32, seat: Seat) -> u32 {
    let order = EntryOrder {
        entries: entries.clone(),
        seat,
    };
    partition_point::<EntryOrder>(&order, 0u32, count)
}

#[derive(CubeType, CubeLaunch)]
struct RosterInput {
    source: Words,
    target: Words,
    leaving: Words,
    joining: Words,
    source_offsets: u32,
    source_members: u32,
    target_offsets: u32,
    target_members: u32,
    groups: u32,
    held: u32,
    left: u32,
    joined: u32,
}

#[cube]
impl RosterInput {
    fn offsets(&self) -> Words {
        self.source.window(self.source_offsets)
    }

    fn members(&self) -> Words {
        self.source.window(self.source_members)
    }

    fn leaving_before(&self, seat: Seat) -> u32 {
        entries_before(&self.leaving, self.left, seat)
    }

    fn joining_before(&self, seat: Seat) -> u32 {
        entries_before(&self.joining, self.joined, seat)
    }

    fn move_group(&mut self, group: u32) {
        let start = Seat { group, member: 0 };
        let offset =
            self.offsets().get(group) - self.leaving_before(start) + self.joining_before(start);
        self.target.set(self.target_offsets + group, offset);
    }

    fn keep_member(&mut self, place: u32) {
        let order = GroupOrder {
            offsets: self.offsets(),
            place,
        };
        let seat = Seat {
            group: partition_point::<GroupOrder>(&order, 0u32, self.groups),
            member: self.members().get(place),
        };
        let left = self.leaving_before(seat);
        let next = entry(&self.leaving, left);
        let leaves = left < self.left && next.group == seat.group && next.member == seat.member;
        if !leaves {
            let place = place - left + self.joining_before(seat);
            self.target.set(self.target_members + place, seat.member);
        }
    }

    fn join_member(&mut self, joining: u32) {
        let seat = entry(&self.joining, joining);
        let offsets = self.offsets();
        let order = MemberOrder {
            members: self.members(),
            member: seat.member,
        };
        let held = partition_point::<MemberOrder>(
            &order,
            offsets.get(seat.group),
            offsets.get(seat.group + 1),
        );
        let place = held - self.leaving_before(seat) + joining;
        self.target.set(self.target_members + place, seat.member);
    }
}

#[system(threads)]
fn change_roster(input: Config<RosterInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item <= input.groups {
        input.move_group(item);
    }
    if item < input.held {
        input.keep_member(item);
    }
    if item < input.joined {
        input.join_member(item);
    }
}

fn sorted_entries(device: &Device, members: &[Member<u32>]) -> CubeTensor {
    let mut entries = members
        .iter()
        .map(|member| [member.group as u32, member.entry])
        .collect::<Vec<_>>();
    entries.sort_unstable();
    device.record_tensor(&entries)
}

impl RosterChange<'_> {
    pub fn run(self, device: &Device) {
        let joined = self.joining.len();
        dispatch(
            device,
            change_roster,
            Tiling::items(self.held.max(joined).max(self.groups + 1)),
            RosterInputLaunch {
                source: self.source.words.buffer_arg(),
                target: self.target.words.buffer_arg(),
                leaving: sorted_entries(device, &self.leaving).buffer_arg(),
                joining: sorted_entries(device, &self.joining).buffer_arg(),
                source_offsets: self.source.offsets as u32,
                source_members: self.source.members as u32,
                target_offsets: self.target.offsets as u32,
                target_members: self.target.members as u32,
                groups: self.groups as u32,
                held: self.held as u32,
                left: self.leaving.len() as u32,
                joined: joined as u32,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::segments::Segmented;
    use anyhow::Result;

    const GROUPS: usize = 23;

    fn place(words: &CubeTensor) -> Roster<'_> {
        Roster {
            words,
            offsets: 2,
            members: 2 + GROUPS + 1,
        }
    }

    fn grouped(homes: &[Option<usize>]) -> Segmented<u32> {
        Segmented::grouped(
            GROUPS,
            homes.iter().enumerate().filter_map(|(entry, &group)| {
                group.map(|group| Member {
                    group,
                    entry: entry as u32,
                })
            }),
        )
    }

    fn members(homes: &[Option<usize>], rows: impl Iterator<Item = usize>) -> Vec<Member<u32>> {
        rows.filter_map(|row| {
            homes[row].map(|group| Member {
                group,
                entry: row as u32,
            })
        })
        .collect()
    }

    #[test]
    fn rosters_follow_members_that_leave_and_join_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        for [held, added, moving] in [
            [1usize, 0usize, 1usize],
            [0, 5, 1],
            [500, 0, 3],
            [500, 40, 7],
            [500, 1, 1000],
            [3, 700, 2],
        ] {
            let before = (0..held)
                .map(|row| (row % 11 > 0).then_some(row * 7 % GROUPS))
                .collect::<Vec<_>>();
            let after = (0..held + added)
                .map(|row| match row % moving == 0 || row >= held {
                    true => (row % 13 > 0).then_some(row * 5 % 17),
                    false => before[row],
                })
                .collect::<Vec<_>>();
            let moved = || (0..held).filter(|row| row % moving == 0);
            let [source, expected] = [&before, &after].map(|homes| grouped(homes));
            let padded = |words: &Segmented<u32>| {
                [0, 0]
                    .into_iter()
                    .chain(words.offsets(0))
                    .chain(words.entries.iter().copied())
                    .collect::<Vec<_>>()
            };
            let words = device.tensor(&padded(&source));
            let target = device.tensor(&vec![0; 2 + GROUPS + 1 + expected.entries.len()]);
            RosterChange {
                source: place(&words),
                target: place(&target),
                groups: GROUPS,
                held: source.entries.len(),
                leaving: members(&before, moved()),
                joining: members(&after, moved().chain(held..held + added)),
            }
            .run(&device);
            assert_eq!(
                device.read(&target)?,
                padded(&expected),
                "{held} held, {added} added, every {moving} moving"
            );
        }
        Ok(())
    }
}
