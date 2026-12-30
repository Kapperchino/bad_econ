use super::*;
use crate::{
    bundle,
    index::Partition,
    play::Play,
    system,
    system::{Group, RowId, System},
    table,
    table::{At, Key, KeyCount, Link, Ref, TableName},
    tally::Sums,
    testing::run_cases,
    world::{TableStore, World},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::random::mix,
    storage::{
        codes::Code,
        words::{Ticks, equal, narrowed, native, plus, quotient, zero},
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
        Fineness::Shared(GroupSize { groups }) => {
            seats.sort_unstable_by_key(|&row| (key(row), row));
            let alike =
                |one: usize, next: usize, bits: u32| shared_bits(key(one), key(next)) >= bits;
            let parts = |bits: u32| seats.chunk_by(|&one, &next| alike(one, next, bits)).count();
            let bits = (3..=BITS)
                .rev()
                .find(|&bits| parts(bits) <= groups)
                .unwrap_or(3);
            seats
                .chunk_by(|&one, &next| alike(one, next, bits))
                .map(|band| band.iter().map(|&row| row as u32).collect())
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
fn one_decision_can_be_shared_by_all_identical_rows_on_gpu() -> Result<()> {
    let device = device(64)?;
    let rows = 10_000;
    let towns = TableStore::numbered::<Town>(&device, TOWNS);
    let people =
        TableStore::filled::<Person, PersonMirror, _>(&device, 0..rows, |people, row, _| {
            people.set_joins(row, 1);
            people.set_wanted(row, 1);
        });
    let world = World::holding(&device, [towns, people]);
    let groups = gathered(&world, rows, Fineness::reaching(1_000, rows));
    let world = world.beside(groups.tables());
    world.play().run(share_wants);
    let people = world.read::<Person>()?;
    assert!((0..rows).all(|row| people.band_wanted(row) == rows as u64));
    assert_eq!(
        (0..rows).map(|row| people.received(row)).sum::<u64>(),
        rows as u64 / 2
    );
    Ok(())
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
            let mut member = people.claim_at(person);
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
    estimate: u32,
    surcharge: u32,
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
    position: RowId,
}

#[cube]
impl Grouping for Herds {
    type Row = Flock;
    type Attribute = Breed;

    fn role(groups: &Herds, row: u32) -> Code<Role> {
        Code::<Role>::load(groups.flocks.at(Ref::<Flock>::new(row)).role())
    }

    fn compatible(_herds: &Herds, row: u32, other: u32) -> bool {
        row % 2 == other % 2
    }

    fn place(groups: &Herds, row: u32, _turn: u32) -> f32 {
        let shepherd = Self::value(groups, row, comptime!(Breed::Shepherd));
        let wool = Self::value(groups, row, comptime!(Breed::Wool));
        f32::cast_from(shepherd * 4 + wool) / 8.0f32
    }

    fn lot(groups: &Herds) -> u32 {
        groups.position.row
    }

    fn loss_floor(groups: &Herds, row: u32, _other: u32) -> f32 {
        f32::cast_from(groups.flocks.at(Ref::<Flock>::new(row)).estimate())
    }

    fn loss(groups: &Herds, row: u32, other: u32, lot: u32) -> f32 {
        let alike = alike::<Herds>(groups, row, other, Tie::Loose);
        let extra = groups.flocks.at(Ref::<Flock>::new(row)).surcharge();
        Self::loss_floor(groups, row, other)
            + f32::cast_from(extra)
            + select(alike, 0.0f32, 1.0f32)
            + select(lot == 2, 0.0f32, 0.5f32)
    }

    fn strain(_herds: &Herds, _row: u32) -> f32 {
        0.0f32.runtime()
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
        assert_eq!(guest % 2, host % 2);
        if role(guest) == Role::Whole {
            assert!(sheep(host) >= sheep(guest));
        }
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
fn packed_mergers_keep_the_original_pair_draw_on_gpu() -> Result<()> {
    let device = device(64)?;
    let flocks = TableStore::filled::<Flock, FlockMirror, _>(&device, 0..7, |flocks, row, _| {
        let role = match row % 2 {
            0 => Role::Whole,
            _ => Role::Apart,
        };
        flocks.set_role(row, role as u32);
        flocks.set_sheep(row, 1);
    });
    let world = World::holding(&device, [flocks]);
    let day = world.play();
    regroup::<Herds>(&day, Regrouping::Daily(Room::new(1)));
    day.run(note_moves);
    world.check()?;
    let flocks = world.read::<Flock>()?;
    assert_eq!(flocks.goes_to(6), 5);
    assert_eq!(flocks.engaged(4), 1);
    assert_eq!(flocks.engaged(0), 0);
    Ok(())
}

#[test]
fn merger_ranking_preserves_ties_and_falls_back_when_the_shortlist_is_too_small_on_gpu()
-> Result<()> {
    let device = device(64)?;
    let limit = matching::PREVIEW_LIMIT as u32;
    for reserve in 1..=4 {
        let flocks =
            TableStore::filled::<Flock, FlockMirror, _>(&device, 0..15, |flocks, row, _| {
                let role = match row % 2 {
                    0 => Role::Whole,
                    _ => Role::Apart,
                };
                flocks.set_role(row, role as u32);
                flocks.set_sheep(row, 1);
                flocks.set_estimate(
                    row,
                    match row {
                        4 => limit,
                        _ => 0,
                    },
                );
                flocks.set_surcharge(
                    row,
                    match row {
                        0 => limit + 1,
                        _ => 0,
                    },
                );
            });
        let world = World::holding(&device, [flocks]);
        let day = world.play();
        regroup::<Herds>(&day, Regrouping::Daily(Room::new(reserve)));
        day.run(note_moves);
        world.check()?;
        let flocks = world.read::<Flock>()?;
        for (place, host) in [8, 12, 4, 0].into_iter().enumerate() {
            let chosen = u32::from(place < reserve as usize);
            assert_eq!(
                flocks.engaged(host),
                chosen,
                "reserve {reserve}, host {host}"
            );
            assert_eq!(flocks.goes_to(host + 2), chosen * (host as u32 + 1));
        }
    }
    Ok(())
}

#[test]
fn uneven_groups_merge_until_the_member_count_would_overflow_on_gpu() -> Result<()> {
    let device = device(64)?;
    for size in [1u32, 50_000, 1_000_000_000, u32::MAX - 1, u32::MAX] {
        let flocks = TableStore::filled::<Flock, FlockMirror, _>(
            &device,
            [size, 0, 1],
            |flocks, row, count| {
                let role = match row {
                    1 => Role::Apart,
                    _ => Role::Whole,
                };
                flocks.set_role(row, role as u32);
                flocks.set_sheep(row, count);
            },
        );
        let world = World::holding(&device, [flocks]);
        let day = world.play();
        regroup::<Herds>(&day, Regrouping::Daily(Room::new(1).limited(3, 3)));
        day.run(note_moves);
        let flocks = world.read::<Flock>()?;
        let merged = u32::from(size < u32::MAX);
        assert_eq!(flocks.goes_to(2), merged, "group of {size}");
        assert_eq!(flocks.engaged(0), merged);
    }
    Ok(())
}

#[test]
fn groups_that_match_merge_and_the_rest_take_empty_rows_on_gpu() -> Result<()> {
    let device = device(64)?;
    let vacant = (0..FLOCKS).filter(|&row| role(row) == Role::Vacant).count() as u32;
    let daily = |reserve| Regrouping::Daily(Room::new(reserve));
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

struct Outcome {
    mean: f64,
    variance: f64,
}

impl Outcome {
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

const CROWDS: usize = 240;
const DAYS: u32 = 30;
const WAGE: u64 = 360;
const LOAF: u64 = 340;
const BASKET: u64 = 5;
const MANY_POOR: Portrait = Portrait {
    shape: Shape::ManyPoor,
    layers: 3,
};
const FEW_RICH: Portrait = Portrait {
    shape: Shape::FewRich,
    layers: 3,
};
const ONE_LONG_TAIL: Portrait = Portrait {
    layers: 1,
    ..FEW_RICH
};
const ONE_POOR_END: Portrait = Portrait {
    layers: 1,
    ..MANY_POOR
};
const TWO_KINDS: Portrait = Portrait {
    shape: Shape::Alike,
    layers: 2,
};

#[table]
pub struct Purse {
    crowd: u32,
    cash: Indexed<Neighbour, u64>,
    least: u64,
    predicted: u32,
    reached: u32,
    missing: u64,
    left: u64,
    members: u32,
}

pub struct Neighbour;

impl Key for Neighbour {
    const COUNT: KeyCount = KeyCount::Fixed(100);
}

#[cube]
fn known_purses(purse: &PurseRow, #[comptime] portrait: Portrait) -> Spread {
    let mut spread = Spread::empty(portrait);
    for member in 0..purse.crowd() {
        spread.admit(&Layer::alike(
            1u32,
            purse.cash(At::<Neighbour>::new(member)),
        ));
    }
    spread
}

#[cube]
fn pay(row: u32, mut spread: Spread, purse: &mut PurseRow) {
    let lot = mix(row);
    purse.set_missing(spread.missing(purse.least(), lot));
    purse.set_predicted(spread.reaching(purse.least(), lot));
    purse.set_reached(spread.charge(purse.least(), lot));
    purse.set_left(spread.amount());
    purse.set_members(spread.members());
}

#[system(over = Purse)]
fn pay_from_purses(id: RowId, mut purse: PurseRow) {
    pay(
        id.row,
        known_purses(&purse, comptime!(MANY_POOR)),
        &mut purse,
    );
}

#[system(over = Purse)]
fn pay_as_few_rich(id: RowId, mut purse: PurseRow) {
    pay(
        id.row,
        known_purses(&purse, comptime!(FEW_RICH)),
        &mut purse,
    );
}

#[system(over = Purse)]
fn pay_as_one_long_tail(id: RowId, mut purse: PurseRow) {
    pay(
        id.row,
        known_purses(&purse, comptime!(ONE_LONG_TAIL)),
        &mut purse,
    );
}

#[system(over = Purse)]
fn pay_as_one_poor_end(id: RowId, mut purse: PurseRow) {
    pay(
        id.row,
        known_purses(&purse, comptime!(ONE_POOR_END)),
        &mut purse,
    );
}

#[system(over = Purse)]
fn pay_as_two_kinds(id: RowId, mut purse: PurseRow) {
    pay(
        id.row,
        known_purses(&purse, comptime!(TWO_KINDS)),
        &mut purse,
    );
}

#[table]
pub struct Month {
    crowd: u32,
    wage: u64,
    cash: Indexed<Neighbour, u64>,
    loaves: u64,
    unpaid: u32,
    broke: u32,
    left: u64,
    members: u32,
}

#[system(over = Month)]
fn live_through_a_month(id: RowId, mut month: MonthRow) {
    let crowd = month.crowd();
    let mut spread = Spread::empty(comptime!(MANY_POOR));
    for member in 0..crowd {
        let cash = month.cash(At::<Neighbour>::new(member));
        spread.admit(&Layer::alike(1u32, cash));
    }
    let mut lot = mix(id.row);
    for _ in 0..comptime!(DAYS) {
        let paid = spread.amount() + month.wage() * u64::cast_from(crowd);
        spread.settle(crowd, paid, comptime!(LOAF).runtime(), lot);
        let shoppers = turnout(mix(lot + 1), crowd, 1u32, comptime!(BASKET as u32));
        let mut visit = spread.depart(shoppers, mix(lot + 6));
        let bill = visit.affordable(
            comptime!(BASKET * LOAF).runtime(),
            comptime!(LOAF).runtime(),
            mix(lot + 2),
        );
        month.set_loaves(month.loaves() + quotient(bill, comptime!(LOAF).runtime()));
        visit.spend(bill, comptime!(LOAF).runtime(), mix(lot + 3));
        spread.join(&visit);
        month.set_unpaid(month.unpaid() + crowd - spread.charge(1u64, mix(lot + 4)));
        lot = mix(lot + 5);
    }
    month.set_broke(crowd - spread.reaching(comptime!(LOAF).runtime(), mix(lot)));
    month.set_left(spread.amount());
    month.set_members(spread.members());
}

fn dealt(seed: u64) -> u64 {
    let word = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (word ^ (word >> 27)) >> 32
}

#[derive(Clone, Copy, Debug, Default)]
struct Totals {
    loaves: u64,
    unpaid: u64,
    broke: u64,
}

impl Totals {
    fn with(self, other: Self) -> Self {
        Self {
            loaves: self.loaves + other.loaves,
            unpaid: self.unpaid + other.unpaid,
            broke: self.broke + other.broke,
        }
    }

    fn of_one_person(cash: u64, wage: u64, person: u32) -> Self {
        let (left, totals) = (0..DAYS).fold((cash, Self::default()), |(cash, totals), day| {
            let shops = dealt(u64::from(person) * 64 + u64::from(day)) * BASKET < 1 << 32;
            let paid = cash + wage;
            let loaves = u64::from(shops) * (paid / LOAF).min(BASKET);
            let cash = paid - loaves * LOAF;
            let day = Self {
                loaves,
                unpaid: u64::from(cash == 0),
                broke: 0,
            };
            (cash.saturating_sub(1), totals.with(day))
        });
        Self {
            broke: u64::from(left < LOAF),
            ..totals
        }
    }
}

#[derive(Clone)]
struct Street {
    cash: Vec<u64>,
    wage: u64,
}

impl Street {
    fn new(number: usize, people: usize) -> Self {
        let draw = |person: usize| dealt(1 << 40 | (number * people + person) as u64);
        let cash = |person: usize| match (number % 4, person % 10) {
            (0, _) => 700,
            (1, 0..3) => 0,
            (1 | 2, _) => draw(person) % 6_000,
            _ => 8_000 + draw(person) % 4_000,
        };
        Self {
            cash: (0..people).map(cash).collect(),
            wage: [WAGE, 0, WAGE / 2, 0][number / 4 % 4],
        }
    }
}

#[test]
fn a_spread_charges_whoever_can_pay_as_its_members_would_on_gpu() -> Result<()> {
    [1, 2, 10, 100].into_iter().try_for_each(|people| {
        let cases = (0..CROWDS)
            .map(|case| (Street::new(case % 4, people), 200 * (case / 4) as u64))
            .collect::<Vec<_>>();
        let table = run_cases::<Purse, _>(
            &device(64)?,
            cases.clone(),
            |purse, row, (street, least): (Street, u64)| {
                purse.set_crowd(row, people as u32);
                purse.set_least(row, least);
                (0..people).for_each(|person| {
                    purse.set_cash(row, person, street.cash[person]);
                });
            },
            pay_from_purses,
        )?;
        let judged = cases.iter().enumerate().map(|(row, (street, least))| {
            let able = street.cash.iter().filter(|&cash| cash >= least).count();
            let missing = |cash: &u64| least.saturating_sub(*cash);
            let missing = street.cash.iter().map(missing).sum::<u64>();
            let reached = table.reached(row) as usize;
            let total = street.cash.iter().sum::<u64>();
            let allowed = match people {
                1..=2 => 0,
                _ => people.div_ceil(5),
            };
            let about = format!("{people} people, row {row}, {least} each");
            assert_eq!(table.predicted(row), table.reached(row), "{about}");
            assert!(
                reached.abs_diff(able) <= allowed,
                "{about}: {reached} for {able}"
            );
            assert_eq!(table.left(row), total - reached as u64 * least, "{about}");
            assert_eq!(table.members(row) as usize, people, "{about}");
            assert!(
                table.missing(row).abs_diff(missing) <= allowed as u64 * least.max(&1),
                "{about}: {} missing instead of {missing}",
                table.missing(row)
            );
            reached as i64 - able as i64
        });
        let bias = judged.sum::<i64>().unsigned_abs() as usize;
        assert!(bias * 50 <= cases.len() * people, "{people} people: {bias}");
        Ok(())
    })
}

#[table]
pub struct Aid {
    crowd: u32,
    cash: Indexed<Neighbour, u64>,
    given: u64,
    line: u64,
    leaving: u32,
    reached: u32,
    above: u64,
    helped: u64,
    taken: u64,
    kept: u64,
    left: u32,
}

#[system(over = Aid)]
fn help_and_part(id: RowId, mut aid: AidRow) {
    let mut spread = Spread::empty(comptime!(MANY_POOR));
    for member in 0..aid.crowd() {
        spread.admit(&Layer::alike(1u32, aid.cash(At::<Neighbour>::new(member))));
    }
    let lot = mix(id.row);
    aid.set_above(spread.above(aid.line(), lot));
    let leaving = spread.depart_poorest(aid.leaving());
    aid.set_taken(leaving.amount());
    aid.set_kept(spread.amount());
    aid.set_left(spread.members());
    spread.join(&leaving);
    spread.raise_poorest(aid.given(), 1u64, lot);
    aid.set_helped(spread.amount());
    aid.set_reached(spread.reaching(aid.line(), lot));
}

fn raised(cash: &[u64], amount: u64) -> Vec<u64> {
    let mut poorest = cash.to_vec();
    poorest.sort_unstable();
    let level = (1..=poorest.len())
        .map(|lifted| (amount + poorest[..lifted].iter().sum::<u64>()) / lifted as u64)
        .min()
        .unwrap_or(0);
    poorest.iter().map(|&cash| cash.max(level)).collect()
}

#[derive(Clone, Copy)]
enum Fortunes {
    LongTail,
    PoorEnd,
    TwoKinds,
}

fn fortunes(kind: Fortunes, people: usize) -> Street {
    let place = |person: usize| (person as f64 + 0.5) / people as f64;
    let cash = |person: usize| match kind {
        Fortunes::LongTail => 600.0 * (1.0 - place(person)).powf(-0.4),
        Fortunes::PoorEnd => 9_000.0 * place(person).powi(3),
        Fortunes::TwoKinds => [500.0, 6_000.0][usize::from(place(person) > 0.7)],
    };
    Street {
        cash: (0..people).map(|person| cash(person) as u64).collect(),
        wage: 0,
    }
}

fn misjudged(kind: Fortunes, rule: impl System) -> Result<f64> {
    const PEOPLE: usize = 100;
    let street = fortunes(kind, PEOPLE);
    let most = *street.cash.iter().max().context("a street has people")?;
    let marks = (1..=CROWDS as u64).map(|step| step * most / CROWDS as u64);
    let table = run_cases::<Purse, _>(
        &device(64)?,
        marks.clone().collect::<Vec<_>>(),
        |purse, row, least: u64| {
            purse.set_crowd(row, PEOPLE as u32);
            purse.set_least(row, least);
            (0..PEOPLE).for_each(|person| {
                purse.set_cash(row, person, street.cash[person]);
            });
        },
        rule,
    )?;
    let total = street.cash.iter().sum::<u64>();
    let wrong = marks.enumerate().map(|(row, least)| {
        let able = street.cash.iter().filter(|&&cash| cash >= least).count();
        let reached = table.reached(row) as usize;
        assert_eq!(table.predicted(row), table.reached(row));
        assert_eq!(table.left(row), total - reached as u64 * least);
        assert_eq!(table.members(row) as usize, PEOPLE);
        reached.abs_diff(able)
    });
    Ok(wrong.sum::<usize>() as f64 / (CROWDS * PEOPLE) as f64)
}

#[test]
fn each_group_describes_its_members_best_with_its_own_shape_on_gpu() -> Result<()> {
    let long_tail = misjudged(Fortunes::LongTail, pay_as_one_long_tail)?;
    let bent_wrongly = misjudged(Fortunes::LongTail, pay_as_one_poor_end)?;
    let poor_end = misjudged(Fortunes::PoorEnd, pay_as_one_poor_end)?;
    let tailed_wrongly = misjudged(Fortunes::PoorEnd, pay_as_one_long_tail)?;
    let two_kinds = misjudged(Fortunes::TwoKinds, pay_as_two_kinds)?;
    let finer = misjudged(Fortunes::LongTail, pay_as_few_rich)?;
    println!(
        "together: long tail {long_tail} or {bent_wrongly}, poor end {poor_end} or {tailed_wrongly}, two kinds {two_kinds}, finer {finer}"
    );
    assert!(long_tail < 0.01 && 3.0 * long_tail < bent_wrongly);
    assert!(poor_end < 0.01 && 3.0 * poor_end < tailed_wrongly);
    assert!(two_kinds < 0.001 && finer < 0.01);
    Ok(())
}

#[test]
fn a_spread_helps_the_poorest_and_lets_them_go_as_its_members_would_on_gpu() -> Result<()> {
    [1, 2, 10, 100].into_iter().try_for_each(|people| {
        let cases = (0..CROWDS)
            .map(|case| (Street::new(case % 4, people), case as u64))
            .collect::<Vec<_>>();
        let line = 1_500;
        let table = run_cases::<Aid, _>(
            &device(64)?,
            cases.clone(),
            |aid, row, (street, case): (Street, u64)| {
                aid.set_crowd(row, people as u32);
                aid.set_given(row, case * 10 * people as u64);
                aid.set_line(row, line);
                aid.set_leaving(row, case as u32 % (people as u32 + 1));
                (0..people).for_each(|person| {
                    aid.set_cash(row, person, street.cash[person]);
                });
            },
            help_and_part,
        )?;
        let (mut off, mut spare, mut taken) = (0i64, [0u64; 2], [0u64; 2]);
        cases.iter().enumerate().for_each(|(row, (street, case))| {
            let given = case * 10 * people as u64;
            let mut cash = street.cash.clone();
            cash.sort_unstable();
            let total = cash.iter().sum::<u64>();
            let leaving = *case as usize % (people + 1);
            assert_eq!(table.taken(row) + table.kept(row), total);
            assert_eq!(table.left(row) as usize, people - leaving);
            assert_eq!(table.helped(row), total + given);
            let after = raised(&cash, given);
            let able = after.iter().filter(|&&cash| cash >= line).count();
            off += i64::from(table.reached(row)) - able as i64;
            spare[0] += table.above(row);
            spare[1] += cash
                .iter()
                .map(|cash| cash.saturating_sub(line))
                .sum::<u64>();
            taken[0] += table.taken(row);
            taken[1] += cash[..leaving].iter().sum::<u64>();
        });
        println!("{people} together: {off} {spare:?} {taken:?}");
        assert!(off.unsigned_abs() as usize * 25 <= CROWDS * people);
        assert!(spare[0].abs_diff(spare[1]) * 50 <= spare[1]);
        assert!(taken[0].abs_diff(taken[1]) * 20 <= taken[1]);
        Ok(())
    })
}

#[test]
fn a_spread_lives_through_a_month_as_its_members_would_on_gpu() -> Result<()> {
    [1, 10, 100].into_iter().try_for_each(|people| {
        let streets = (0..CROWDS * 100 / people)
            .map(|number| Street::new(number, people))
            .collect::<Vec<_>>();
        let table = run_cases::<Month, _>(
            &device(64)?,
            streets.clone(),
            |month, row, street: Street| {
                month.set_crowd(row, people as u32);
                month.set_wage(row, street.wage);
                (0..people).for_each(|person| {
                    month.set_cash(row, person, street.cash[person]);
                });
            },
            live_through_a_month,
        )?;
        let real =
            streets
                .iter()
                .enumerate()
                .fold(Totals::default(), |totals, (number, street)| {
                    street
                        .cash
                        .iter()
                        .enumerate()
                        .fold(totals, |totals, (person, &cash)| {
                            let person = (number * people + person) as u32;
                            totals.with(Totals::of_one_person(cash, street.wage, person))
                        })
                });
        let grouped = (0..streets.len()).fold(Totals::default(), |totals, row| {
            totals.with(Totals {
                loaves: table.loaves(row),
                unpaid: table.unpaid(row).into(),
                broke: table.broke(row).into(),
            })
        });
        println!("{people} together: {grouped:?} for {real:?}");
        streets.iter().enumerate().for_each(|(row, street)| {
            let opening = street.cash.iter().sum::<u64>();
            let earned = street.wage * people as u64 * u64::from(DAYS);
            let rent = u64::from(DAYS) * people as u64 - u64::from(table.unpaid(row));
            assert_eq!(
                table.left(row) + table.loaves(row) * LOAF + rent,
                opening + earned,
                "{people} people, row {row}"
            );
            assert_eq!(table.members(row) as usize, people);
        });
        let everyone = (CROWDS * 100) as u64;
        assert!(grouped.loaves.abs_diff(real.loaves) * 50 <= real.loaves);
        assert!(grouped.broke.abs_diff(real.broke) * 50 <= everyone);
        assert!(grouped.unpaid.abs_diff(real.unpaid) * 50 <= everyone * u64::from(DAYS));
        Ok(())
    })
}

#[system(over = Purse)]
fn price_whole_loaves(mut purse: PurseRow) {
    let money = Layer::alike(purse.crowd(), purse.least() * u64::cast_from(purse.crowd()));
    let price = comptime!(LOAF).runtime();
    purse.set_left(money.spendable(price, 0u32, comptime!(Shape::Alike)));
    purse.set_missing(money.affordable(2u64 * price, price, 0u32, comptime!(Shape::Alike)));
}

#[test]
fn identical_shoppers_pay_only_for_whole_loaves_on_gpu() -> Result<()> {
    let balances = [LOAF - 1, LOAF, 2 * LOAF - 1, 2 * LOAF];
    for people in [2, 100, 1_000_000_000] {
        let table = run_cases::<Purse, _>(
            &device(64)?,
            balances,
            |purse, row, balance| {
                purse.set_crowd(row, people);
                purse.set_least(row, balance);
            },
            price_whole_loaves,
        )?;
        for (row, balance) in balances.into_iter().enumerate() {
            let bill = balance / LOAF * LOAF * u64::from(people);
            assert_eq!(table.left(row), bill);
            assert_eq!(table.missing(row), bill);
        }
    }
    Ok(())
}

#[system(over = Purse)]
fn shop_every_day(id: RowId, mut purse: PurseRow) {
    let mut spread = known_purses(&purse, comptime!(MANY_POOR));
    let mut lot = mix(id.row);
    for _ in 0..comptime!(DAYS) {
        let bill = spread.spendable(comptime!(LOAF).runtime(), lot);
        spread.spend(bill, comptime!(LOAF).runtime(), mix(lot + 1));
        lot = mix(lot + 2);
    }
    purse.set_reached(spread.reaching(purse.least(), lot));
    purse.set_left(spread.amount());
    purse.set_members(spread.members());
}

#[test]
fn people_too_poor_for_a_loaf_keep_their_change_on_gpu() -> Result<()> {
    const PEOPLE: usize = 100;
    const RENT: u64 = 10;
    let streets = (0..CROWDS)
        .map(|number| Street {
            cash: (0..PEOPLE)
                .map(|person| {
                    let draw = dealt((number * PEOPLE + person) as u64);
                    match person % 4 {
                        0 => 3_000 + draw % 3_000,
                        _ => draw % LOAF,
                    }
                })
                .collect(),
            wage: 0,
        })
        .collect::<Vec<_>>();
    let table = run_cases::<Purse, _>(
        &device(64)?,
        streets.clone(),
        |purse, row, street: Street| {
            purse.set_crowd(row, PEOPLE as u32);
            purse.set_least(row, RENT);
            (0..PEOPLE).for_each(|person| purse.set_cash(row, person, street.cash[person]));
        },
        shop_every_day,
    )?;
    let change = |cash: &u64| cash % LOAF;
    let everybody = || streets.iter().flat_map(|street| &street.cash);
    let able = everybody().filter(|cash| change(cash) >= RENT).count();
    let kept = everybody().map(change).sum::<u64>();
    let reached = (0..CROWDS)
        .map(|row| table.reached(row) as usize)
        .sum::<usize>();
    let left = (0..CROWDS).map(|row| table.left(row)).sum::<u64>();
    (0..CROWDS).for_each(|row| assert_eq!(table.members(row) as usize, PEOPLE));
    println!("{reached} for {able}, {left} for {kept}");
    assert!(reached.abs_diff(able) * 20 <= able, "{reached} for {able}");
    assert!(left.abs_diff(kept) * 10 <= kept, "{left} for {kept}");
    Ok(())
}

#[system(over = Purse)]
fn share_a_haul(id: RowId, mut purse: PurseRow) {
    let mut spread = known_purses(&purse, comptime!(MANY_POOR));
    spread.spend(purse.least(), comptime!(LOAF).runtime(), mix(id.row));
    purse.set_reached(spread.reaching(1u64, mix(id.row)));
    purse.set_left(spread.amount());
    purse.set_members(spread.members());
}

#[test]
fn a_haul_too_small_for_everybody_is_shared_in_whole_loaves_on_gpu() -> Result<()> {
    const PEOPLE: u64 = 10;
    const EACH: u64 = 2;
    let hauls = (0..=PEOPLE * EACH).collect::<Vec<_>>();
    let table = run_cases::<Purse, _>(
        &device(64)?,
        hauls.clone(),
        |purse, row, loaves: u64| {
            purse.set_crowd(row, PEOPLE as u32);
            purse.set_least(row, loaves * LOAF);
            (0..PEOPLE as usize).for_each(|person| purse.set_cash(row, person, EACH * LOAF));
        },
        share_a_haul,
    )?;
    hauls.iter().enumerate().for_each(|(row, loaves)| {
        let unspent = PEOPLE * EACH - loaves;
        assert_eq!(table.left(row), unspent * LOAF, "{loaves} loaves");
        assert_eq!(u64::from(table.members(row)), PEOPLE, "{loaves} loaves");
        assert_eq!(
            u64::from(table.reached(row)),
            unspent.min(PEOPLE),
            "{loaves} loaves"
        );
    });
    Ok(())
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
            let spread = Outcome::of(|row| polls.came(row));
            assert!(Outcome::near(spread.mean, f64::from(people) * share));
            assert!(Outcome::near(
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
            let spread = Outcome::of(|row| polls.found(row));
            assert!(Outcome::near(spread.mean, f64::from(chosen) * share));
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

const CREW: usize = 25;
const CREWS: usize = 400;
const VISITS: u32 = 3;

pub struct Visit;

impl Key for Visit {
    const COUNT: KeyCount = KeyCount::Fixed(VISITS);
}

pub struct Tier;

impl Key for Tier {
    const COUNT: KeyCount = KeyCount::Fixed(3);
}

#[table]
pub struct Wallet {
    crowd: u32,
    price: u64,
    units: u32,
    wanted: u64,
    received: Indexed<Visit, u64>,
    broke: u32,
    members: Indexed<Tier, u32>,
    amount: Indexed<Tier, u64>,
    height: Indexed<Tier, u32>,
}

#[table]
pub struct Party {
    units: u64,
}

#[cube]
fn held(wallet: &mut WalletRow) -> Spread {
    let mut spread = Spread::resuming(wallet.broke(), comptime!(MANY_POOR));
    for tier in 0..3u32 {
        let at = At::<Tier>::new(tier);
        spread.restore(&Layer {
            members: wallet.members(at),
            amount: wallet.amount(at),
            height: wallet.height(at),
        });
    }
    spread
}

#[cube]
fn hold(wallet: &mut WalletRow, spread: &Spread) {
    wallet.set_broke(spread.broke());
    for tier in 0..3u32 {
        let at = At::<Tier>::new(tier);
        let layer = spread.layer(tier);
        wallet.set_members(at, layer.members);
        wallet.set_amount(at, layer.amount);
        wallet.set_height(at, layer.height);
    }
}

#[cube]
fn buy(wallet: &mut WalletRow, visit: u32) {
    let units = wallet.units();
    if !(units + visit).is_multiple_of(3) {
        let price = wallet.price() * u64::cast_from(visit + 1);
        let mut spread = held(wallet);
        spread.sell(units, price, price * 2, mix(mix(wallet.id().row()) + visit));
        hold(wallet, &spread);
    }
}

#[system(over = Wallet)]
fn open_wallets(mut wallet: WalletRow) {
    let row = wallet.id().row();
    let mut spread = Spread::empty(comptime!(MANY_POOR));
    for member in 0..wallet.crowd() {
        let cash = u64::cast_from(mix(mix(row) + member) >> 18);
        spread.admit(&Layer::alike(1u32, cash));
    }
    hold(&mut wallet, &spread);
}

#[cube]
fn share_haul(party: &PartyRow, wallets: &Wallets, group: &Group) {
    let first = party.id().row() * comptime!(CREW as u32);
    let past = first + comptime!(CREW as u32);
    for visit in 0..comptime!(VISITS) {
        let mut wanted = 0u64;
        for row in group.split(first, past) {
            let wallet = wallets.at(Ref::<Wallet>::new(row));
            wanted += wallet.wanted() >> u64::cast_from(visit);
        }
        let wanted = narrowed(group.sum64(wanted));
        let mut split = Split::new(narrowed(party.units()), wanted);
        for start in range_stepped(first, past, group.width()) {
            let row = start + group.lane();
            let mut wanted = zero();
            if row < past {
                let wallet = wallets.at(Ref::<Wallet>::new(row));
                wanted = narrowed(wallet.wanted() >> u64::cast_from(visit));
            }
            let part = split.next_across(wanted, group);
            if !equal(part, zero()) {
                let mut wallet = wallets.claim_at(Ref::<Wallet>::new(row));
                wallet.set_received(At::<Visit>::new(visit), native(part));
                buy(&mut wallet, visit);
            }
        }
    }
}

#[system(over = Wallet)]
fn buy_alone(mut wallet: WalletRow) {
    for visit in 0..comptime!(VISITS) {
        if wallet.received(At::<Visit>::new(visit)) > 0 {
            buy(&mut wallet, visit);
        }
    }
}

#[system(over = Party)]
fn share_in_turn(party: PartyRow, wallets: Wallets) {
    share_haul(&party, &wallets, &Group::alone());
}

#[system(over = Party, lanes = Search)]
fn share_together(party: PartyRow, wallets: Wallets, group: Group) {
    share_haul(&party, &wallets, &group);
}

fn wallets_after(device: &Device, rule: impl FnOnce(&Play<'_>)) -> Result<Vec<Vec<u64>>> {
    let world = World::holding(
        device,
        [
            TableStore::written::<Wallet, WalletMirror>(device, CREW * CREWS, |wallets| {
                (0..CREW * CREWS).for_each(|row| {
                    wallets.set_crowd(row, 1 + row as u32 % 9);
                    wallets.set_price(row, 40 * (1 + row as u64 % 11));
                    wallets.set_units(row, 1 + row as u32 % 4);
                    wallets.set_wanted(row, wanted(row));
                });
            }),
            TableStore::written::<Party, PartyMirror>(device, CREWS, |parties| {
                (0..CREWS).for_each(|row| parties.set_units(row, wanted(5 * row + 1) + row as u64));
            }),
        ],
    );
    world.play().run(open_wallets);
    rule(&world.play());
    let wallets = world.read::<Wallet>()?;
    Ok((0..CREW * CREWS)
        .map(|row| {
            (0..VISITS as usize)
                .map(|visit| wallets.received(row, visit))
                .chain([u64::from(wallets.broke(row))])
                .chain((0..3).flat_map(|tier| {
                    [
                        u64::from(wallets.members(row, tier)),
                        wallets.amount(row, tier),
                        u64::from(wallets.height(row, tier)),
                    ]
                }))
                .collect()
        })
        .collect())
}

fn differing(some: &[Vec<u64>], others: &[Vec<u64>]) -> String {
    let rows = (0..some.len())
        .filter(|&row| some[row] != others[row])
        .collect::<Vec<_>>();
    let first = rows.first().map(|&row| (row, &some[row], &others[row]));
    format!(
        "{} of {} differ, the first {first:?}",
        rows.len(),
        some.len()
    )
}

#[test]
fn a_crew_sells_from_wallets_exactly_as_single_buyers_do_on_gpu() -> Result<()> {
    let device = device(64)?;
    let in_turn = wallets_after(&device, |day| {
        day.run(share_in_turn);
    })?;
    let together = wallets_after(&device, |day| {
        day.run(share_together);
    })?;
    let singly = wallets_after(&device, |day| {
        day.run(share_in_turn).run(open_wallets).run(buy_alone);
    })?;
    assert!(
        in_turn == singly,
        "in turn: {}",
        differing(&in_turn, &singly)
    );
    assert!(
        together == singly,
        "together: {}",
        differing(&together, &singly)
    );
    Ok(())
}
