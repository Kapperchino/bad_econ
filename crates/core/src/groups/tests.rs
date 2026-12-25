use super::*;
use crate::{
    bundle,
    index::Partition,
    play::Play,
    system,
    system::RowId,
    table,
    table::{At, Link, Ref, TableName, Unique},
    tally::Sums,
    testing::run_cases,
    world::{TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::random::mix,
    storage::{
        codes::Code,
        words::{Ticks, narrowed, native, plus, zero},
    },
    testing::device,
};
use cubecl::prelude::*;

const TOWNS: usize = 7;
const STREETS: usize = 1 << 20;
const WEALTH_BITS: u32 = 12;

attributes! {
    pub enum Household {
        Town: Strict,
        Street: Loose,
        Wealth: Fine,
    }
}

#[table]
pub struct Town {
    founded: u32,
}

#[table]
pub struct Band {
    wanted: Ticks,
}

#[table]
pub struct Person {
    joins: u32,
    traits: Indexed<Each<Household>, u32>,
    wanted: Ticks,
    received: Ticks,
    band_wanted: Ticks,
}

#[table]
pub struct Place {
    traits: Indexed<Each<Household>, u32>,
    band: Link<Band>,
}

impl Member for Place {
    type Attribute = Household;
    type Traits = place::traits;
    type Group = place::band;

    fn values(attribute: Household, world: &World) -> usize {
        match attribute {
            Household::Town => world.table(Town::NAME).rows,
            Household::Street => STREETS,
            Household::Wealth => 1 << WEALTH_BITS,
        }
    }
}

fn joins(row: usize) -> bool {
    row % 11 != 3
}

fn value(attribute: Household, row: usize) -> u32 {
    match attribute {
        Household::Town => (row * row % TOWNS) as u32,
        Household::Street => (row % 5 * 200_003) as u32,
        Household::Wealth => (row * 2_654_435_761 % 5_003) as u32,
    }
}

fn wanted(row: usize) -> u64 {
    match row % 5 {
        0 => 0,
        1 => 1 << 34,
        rest => (row * rest) as u64,
    }
}

fn world(device: &Device, rows: usize) -> World {
    let towns = TableStore::numbered::<Town>(device, TOWNS);
    let people =
        TableStore::filled::<Person, PersonMirror, _>(device, 0..rows, |people, row, _| {
            Household::ALL.into_iter().for_each(|attribute| {
                people.set_traits(row, attribute as usize, value(attribute, row));
            });
            people.set_joins(row, u32::from(joins(row)));
            people.set_wanted(row, wanted(row));
        });
    World::holding(device, [towns, people])
}

const TOWN_START: u32 = 20 + WEALTH_BITS;
const BITS: u32 = 3 + TOWN_START;

fn key(row: usize) -> u64 {
    let of = |attribute| u64::from(value(attribute, row));
    of(Household::Town) << TOWN_START
        | of(Household::Street) << WEALTH_BITS
        | of(Household::Wealth).min((1 << WEALTH_BITS) - 1)
}

fn shared_bits(one: u64, other: u64) -> u32 {
    match BITS - (u64::BITS - (one ^ other).leading_zeros()) {
        0..3 => 0,
        3..23 => 3,
        shared => shared,
    }
}

fn expected(rows: usize, fineness: Fineness) -> Vec<Vec<u32>> {
    let mut seats = (0..rows).filter(|&row| joins(row)).collect::<Vec<_>>();
    match fineness {
        Fineness::Alone => seats.into_iter().map(|row| vec![row as u32]).collect(),
        Fineness::Shared(GroupSize { groups, largest }) => {
            seats.sort_unstable_by_key(|&row| (key(row), row));
            let room = groups.saturating_sub(rows.div_ceil(largest));
            let alike =
                |one: usize, next: usize, bits: u32| shared_bits(key(one), key(next)) >= bits;
            let parts = |bits: u32| seats.chunk_by(|&one, &next| alike(one, next, bits)).count();
            let bits = (3..=BITS)
                .rev()
                .find(|&bits| parts(bits) <= room)
                .unwrap_or(3);
            seats
                .iter()
                .enumerate()
                .collect::<Vec<_>>()
                .chunk_by(|&(_, &one), &(seat, &next)| {
                    alike(one, next, bits) && !seat.is_multiple_of(largest)
                })
                .map(|band| band.iter().map(|&(_, &row)| row as u32).collect())
                .collect()
        }
    }
}

#[system(over = Place)]
fn take_places(mut place: PlaceRow, people: Persons) {
    let person = people.at(Ref::<Person>::beside(place.id()));
    if person.joins() > 0 {
        for attribute in Household::ALL {
            let at = At::<Each<Household>>::new(comptime!(attribute as u32));
            place.set_traits(at, person.traits(at));
        }
        place.set_band(Link::<Band>::some(Ref::<Band>::new(0u32)));
    }
}

fn gathered(world: &World, rows: usize, fineness: Fineness) -> Groups {
    Groups::gather::<Place>(world, rows, fineness, |day| {
        day.run(take_places);
    })
}

fn cases() -> impl Iterator<Item = (usize, Fineness)> {
    [1usize, 63, 64, 1_000, 70_000]
        .into_iter()
        .flat_map(|rows| {
            [rows, rows.div_ceil(3), rows.div_ceil(20), 20, 1]
                .map(|groups| (rows, Fineness::reaching(groups, rows)))
        })
}

#[test]
fn people_share_a_band_when_their_attributes_match_on_gpu() -> Result<()> {
    let device = device(64)?;
    cases().try_for_each(|(rows, fineness)| {
        let world = world(&device, rows);
        let bands = gathered(&world, rows, fineness);
        assert_eq!(bands.members(), rows);
        match bands {
            Groups::Apart(_) => assert_eq!(fineness, Fineness::Alone),
            Groups::Together { .. } => {
                let world = world.beside(bands.tables());
                let mut held = world.grouped::<Partition<place::band>>()?;
                let expected = expected(rows, fineness);
                assert_eq!(held.len(), bands.count());
                assert!(held.split_off(expected.len()).iter().all(Vec::is_empty));
                assert_eq!(held, expected, "{rows} rows, {fineness:?}");
            }
        }
        Ok(())
    })
}

#[test]
fn bands_never_mix_towns_and_stay_within_their_number() {
    [1_000usize, 70_000].into_iter().for_each(|rows| {
        [rows / 2, rows / 5, rows / 20]
            .into_iter()
            .for_each(|groups| {
                let bands = expected(rows, Fineness::reaching(groups, rows));
                assert!(bands.len() <= groups && 3 * bands.len() >= groups);
                assert!(bands.iter().all(|band| {
                    let town = |row: u32| value(Household::Town, row as usize);
                    band.iter().all(|&row| town(row) == town(band[0]))
                }));
            });
    });
}

#[system(over = Band)]
fn share_wants(id: RowId, people: Persons, members: GroupMembers<Place>) {
    let first = members.first(id.row);
    let past = members.past(id.row);
    let mut total = zero();
    for seat in first..past {
        let person = people.at(Ref::<Person>::beside(members.member(seat)));
        if person.joins() > 0 {
            total = plus(total, person.wanted()).value;
        }
    }
    let half = narrowed(native(total) / 2);
    let mut split = Split::new(half, total);
    for seat in first..past {
        let person = Ref::<Person>::beside(members.member(seat));
        if people.at(person).joins() > 0 {
            let part = split.next(people.at(person).wanted());
            let mut member = people.claim(Unique::<Person>::assume(person));
            member.set_received(part);
            member.set_band_wanted(total);
        }
    }
}

#[test]
fn one_rule_shares_exactly_what_it_received_with_and_without_groups_on_gpu() -> Result<()> {
    let device = device(64)?;
    cases().try_for_each(|(rows, fineness)| {
        let world = world(&device, rows);
        let world = world.beside(gathered(&world, rows, fineness).tables());
        world.play().run(share_wants);
        let people = world.read::<Person>()?;
        expected(rows, fineness).iter().for_each(|band| {
            let rows = || band.iter().map(|&row| row as usize);
            let total = rows().map(wanted).sum::<u64>();
            assert_eq!(
                rows().map(|row| people.received(row)).sum::<u64>(),
                total / 2
            );
            assert!(rows().all(|row| people.received(row) <= wanted(row)));
            assert!(rows().all(|row| people.band_wanted(row) == total));
        });
        Ok(())
    })
}

attributes! {
    pub enum Breed {
        Pasture: Strict,
        Brand: Strict,
        Shepherd: Loose,
        Wool: Loose,
        Name: Fine,
    }
}

#[table]
pub struct Flock {
    sheep: u32,
    role: u32,
    traits: Indexed<Each<Breed>, u32>,
    comes_from: u32,
    goes_to: u32,
    engaged: u32,
}

#[bundle]
pub struct Herds {
    flocks: Flocks,
}

#[cube]
impl Grouping for Herds {
    type Row = Flock;
    type Attribute = Breed;

    fn role(groups: &Herds, row: u32) -> Code<Role> {
        Code::<Role>::load(groups.flocks.at(Ref::<Flock>::new(row)).role())
    }

    fn members(groups: &Herds, row: u32) -> u32 {
        groups.flocks.at(Ref::<Flock>::new(row)).sheep()
    }

    fn value(groups: &Herds, row: u32, #[comptime] attribute: Breed) -> u32 {
        groups
            .flocks
            .at(Ref::<Flock>::new(row))
            .traits(At::<Each<Breed>>::new(comptime!(attribute as u32)))
    }
}

#[system(over = Flock)]
fn note_moves(
    mut flock: FlockRow,
    transfers: Sums<Transfers<Herds>>,
    engagements: Sums<Engagements<Herds>>,
) {
    let row = flock.id().row();
    flock.set_comes_from(transfers.first(row));
    flock.set_goes_to(transfers.second(row));
    flock.set_engaged(engagements.first(row));
}

const FLOCKS: usize = 5_000;
const LARGEST: u32 = 60;

fn role(row: usize) -> Role {
    match row % 16 {
        0 => Role::Vacant,
        1 | 9 => Role::Parting,
        2 => Role::Leaving,
        3 => Role::Apart,
        _ => Role::Whole,
    }
}

fn trait_of(attribute: Breed, row: usize) -> u32 {
    match attribute {
        Breed::Pasture => (row % 3) as u32,
        Breed::Brand => (row / 7 % 5) as u32,
        Breed::Shepherd => (row / 3 % 2) as u32,
        Breed::Wool => (row / 11 % 4) as u32,
        Breed::Name => row as u32,
    }
}

fn sheep(row: usize) -> u32 {
    (row * 31 % 40) as u32
}

fn same(tie: Tie, one: usize, other: usize) -> bool {
    Breed::ALL
        .into_iter()
        .filter(|attribute| attribute.tie() == tie)
        .all(|attribute| trait_of(attribute, one) == trait_of(attribute, other))
}

struct Moves {
    adopted: usize,
    seated: usize,
    merged: usize,
    unlike: usize,
}

fn moves(device: &Device, regrouping: Regrouping) -> Result<Moves> {
    let flocks =
        TableStore::filled::<Flock, FlockMirror, _>(device, 0..FLOCKS, |flocks, row, _| {
            Breed::ALL.into_iter().for_each(|attribute| {
                flocks.set_traits(row, attribute as usize, trait_of(attribute, row));
            });
            flocks.set_role(row, role(row) as u32);
            flocks.set_sheep(row, sheep(row));
        });
    let world = World::holding(device, [flocks]);
    let day: Play<'_> = world.play();
    regroup::<Herds>(&day, regrouping);
    day.run(note_moves);
    let flocks = world.read::<Flock>()?;
    let source = |row: usize| (flocks.comes_from(row) as usize).checked_sub(1);
    let host = |row: usize| (flocks.goes_to(row) as usize).checked_sub(1);
    let joined = (0..FLOCKS)
        .filter_map(|row| host(row).map(|host| (row, host)))
        .collect::<Vec<_>>();
    let seated = (0..FLOCKS)
        .filter_map(|row| source(row).map(|source| (row, source)))
        .collect::<Vec<_>>();
    joined.iter().for_each(|&(guest, host)| {
        assert_eq!(role(host), Role::Whole);
        assert!(matches!(role(guest), Role::Whole | Role::Parting));
        assert!(same(Tie::Strict, guest, host));
        assert!(sheep(guest) + sheep(host) <= LARGEST);
    });
    seated.iter().for_each(|&(seat, source)| {
        assert_eq!(role(seat), Role::Vacant);
        assert!(matches!(role(source), Role::Parting | Role::Leaving));
    });
    (0..FLOCKS).for_each(|row| {
        let hosting = joined.iter().filter(|&&(_, host)| host == row).count();
        let parting = seated.iter().filter(|&&(_, source)| source == row).count();
        assert_eq!(flocks.engaged(row) as usize, hosting + parting);
        let moving = usize::from(host(row).is_some()) + usize::from(source(row).is_some());
        assert!(hosting + parting + moving <= 1);
    });
    let adopted = joined
        .iter()
        .filter(|&&(guest, _)| role(guest) == Role::Parting)
        .count();
    Ok(Moves {
        adopted,
        seated: seated.len(),
        merged: joined.len() - adopted,
        unlike: joined
            .iter()
            .filter(|&&(guest, host)| !same(Tie::Loose, guest, host))
            .count(),
    })
}

#[test]
fn groups_that_match_merge_and_the_rest_take_empty_rows_on_gpu() -> Result<()> {
    let device = device(64)?;
    let vacant = (0..FLOCKS).filter(|&row| role(row) == Role::Vacant).count() as u32;
    let daily = |reserve| Regrouping::Daily(Room::new(1, LARGEST / 4, reserve));
    let roomy = moves(&device, daily(vacant))?;
    assert!(roomy.adopted > 0 && roomy.seated > 0 && roomy.merged > 0);
    assert_eq!(roomy.unlike, 0);
    let crowded = moves(&device, daily(4 * vacant))?;
    assert!(crowded.unlike > 0);
    assert!(crowded.adopted + crowded.merged > roomy.adopted + roomy.merged);
    let never = moves(&device, Regrouping::Never)?;
    assert_eq!(never.adopted + never.seated + never.merged, 0);
    Ok(())
}

#[table]
pub struct Poll {
    people: u32,
    odds: u32,
    whole: u32,
    chosen: u32,
    marked: u32,
    came: u32,
    found: u32,
}

#[system(over = Poll)]
fn ask_around(id: RowId, mut poll: PollRow) {
    let draw = mix(id.row + 1);
    poll.set_came(turnout(draw, poll.people(), poll.odds(), poll.whole()));
    poll.set_found(picked(draw, poll.chosen(), poll.marked(), poll.people()));
}

const POLLS: usize = 40_000;

#[derive(Clone, Copy)]
struct Asked {
    people: u32,
    odds: u32,
    of: u32,
    chosen: u32,
    marked: u32,
}

fn asked(cases: Vec<Asked>) -> Result<PollMirror> {
    run_cases::<Poll, _>(
        &device(64)?,
        cases,
        |poll, row, case: Asked| {
            poll.set_people(row, case.people);
            poll.set_odds(row, case.odds);
            poll.set_whole(row, case.of);
            poll.set_chosen(row, case.chosen);
            poll.set_marked(row, case.marked);
        },
        ask_around,
    )
}

struct Spread {
    mean: f64,
    variance: f64,
}

impl Spread {
    fn of(counts: impl Fn(usize) -> u32) -> Self {
        let rows = POLLS as f64;
        let mean = (0..POLLS).map(|row| f64::from(counts(row))).sum::<f64>() / rows;
        let variance = (0..POLLS)
            .map(|row| (f64::from(counts(row)) - mean).powi(2))
            .sum::<f64>()
            / rows;
        Self { mean, variance }
    }

    fn near(value: f64, expected: f64) -> bool {
        (value - expected).abs() <= 0.1 * expected
    }
}

#[test]
fn a_group_turns_out_as_its_people_would_one_by_one_on_gpu() -> Result<()> {
    [(1, 300), (5, 300), (16, 300), (100, 5), (1_000, 1)]
        .into_iter()
        .try_for_each(|(people, odds)| {
            let polls = asked(vec![
                Asked {
                    people,
                    odds,
                    of: 1_000,
                    chosen: 0,
                    marked: 0,
                };
                POLLS
            ])?;
            let share = f64::from(odds) / 1_000.0;
            let spread = Spread::of(|row| polls.came(row));
            assert!(Spread::near(spread.mean, f64::from(people) * share));
            assert!(Spread::near(
                spread.variance,
                f64::from(people) * share * (1.0 - share)
            ));
            Ok(())
        })
}

#[test]
fn those_who_leave_take_a_fair_share_of_the_marked_along_on_gpu() -> Result<()> {
    [(10, 5, 4), (10, 9, 5), (40, 4, 10), (40, 38, 30)]
        .into_iter()
        .try_for_each(|(people, chosen, marked)| {
            let polls = asked(vec![
                Asked {
                    people,
                    odds: 0,
                    of: 1,
                    chosen,
                    marked,
                };
                POLLS
            ])?;
            let share = f64::from(marked) / f64::from(people);
            let spread = Spread::of(|row| polls.found(row));
            assert!(Spread::near(spread.mean, f64::from(chosen) * share));
            let staying = people - chosen;
            assert!((0..POLLS).all(|row| {
                let found = polls.found(row);
                found <= marked.min(chosen) && marked - found <= staying
            }));
            Ok(())
        })
}

#[test]
fn everybody_or_nobody_turns_out_in_the_largest_groups_on_gpu() -> Result<()> {
    let cases = [0, 1, 7, 17, 1_000_003, u32::MAX]
        .into_iter()
        .flat_map(|people| {
            [0, 1_000].map(|odds| Asked {
                people,
                odds,
                of: 1_000,
                chosen: people,
                marked: people / 1_000 * odds,
            })
        })
        .collect::<Vec<_>>();
    let polls = asked(cases.clone())?;
    cases.into_iter().enumerate().for_each(|(row, case)| {
        assert_eq!(polls.came(row), case.people * (case.odds / case.of));
        assert_eq!(polls.found(row), case.marked);
    });
    Ok(())
}
