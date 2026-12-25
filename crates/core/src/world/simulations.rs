use crate::prelude::*;
use crate::world::DayProfile;
use crate::{
    fault::{ArithmeticUnderflow, Fault, FaultId},
    index::{Partition, SortedBy},
    system::{Reach, System, Touch, Walk},
    table::ColumnMarker,
};
use anyhow::Result;
use bad_econ_compute::{Device, gpu::ledger::Scope};

fn scattered(row: usize, salt: u32) -> f32 {
    let mixed = (row as u32 ^ salt)
        .wrapping_mul(0x9e37_79b1)
        .rotate_left(13)
        .wrapping_mul(0x85eb_ca77);
    (mixed >> 8) as f32 / (1 << 24) as f32
}

fn close(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= 1e-3 * expected.abs().max(1.0)
}

#[table]
pub struct Patch {
    alive: bool,
    age: u32,
}

#[system(over = Patch)]
fn live(mut patch: PatchRow, patches: Patchs) {
    let mut neighbours = 0u32;
    for other in patches.around(patch.id()) {
        neighbours += u32::cast_from(patches.at(other).alive());
    }
    let alive = neighbours == 3 || (neighbours == 2 && patch.alive());
    patch.set_alive(alive);
    patch.set_age(select(alive, patch.age() + 1, 0));
}

const FIELD: LatticeShape = LatticeShape::new(37, 23);

fn seeded(row: usize) -> bool {
    scattered(row, 5) < 0.4
}

fn lived(alive: &[bool]) -> Vec<bool> {
    let (width, height) = (FIELD.width(), FIELD.height());
    (0..FIELD.rows())
        .map(|row| {
            let neighbours = (0..9)
                .filter(|&step| step != 4)
                .filter(|step| {
                    let x = (row % width + width + step % 3 - 1) % width;
                    let y = (row / width + height + step / 3 - 1) % height;
                    alive[y * width + x]
                })
                .count();
            neighbours == 3 || (neighbours == 2 && alive[row])
        })
        .collect()
}

#[test]
fn a_lattice_steps_every_cell_from_the_same_moment_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .lattice::<Patch>(FIELD, |patches, row| patches.set_alive(row, seeded(row)))
        .step(live);
    let mut world = builder.open(1)?;
    let mut expected = (0..FIELD.rows()).map(seeded).collect::<Vec<_>>();
    for days in [1, 4, 70] {
        world.run(days)?;
        expected = (0..days).fold(expected, |alive, _| lived(&alive));
        let patches = world.read::<Patch>()?;
        let actual = (0..FIELD.rows())
            .map(|row| patches.alive(row))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected, "after {} days", world.moment.day);
    }
    assert!(expected.contains(&true));
    Ok(())
}

#[table]
pub struct Boid {
    #[sight(2.0)]
    position: Vec2,
    crowd: u32,
    nearest: f32,
    pull: Vec2,
}

#[parameters]
pub struct Sight {
    reach: f32,
}

#[system(over = Boid)]
fn look_around(mut boid: BoidRow, near: Near<boid::position>, sight: Sight) {
    let mut crowd = 0u32;
    let mut nearest = 1000.0f32;
    let mut pull = Vec2::zero();
    for other in near.within(boid.position(), sight.reach).except(boid.id()) {
        crowd += 1;
        nearest = min(nearest, other.distance());
        pull += other.offset;
    }
    boid.set_crowd(crowd);
    boid.set_nearest(nearest);
    boid.set_pull(pull);
}

const BOIDS: usize = 1500;

fn perch(row: usize) -> Vec2 {
    Vec2 {
        x: scattered(row, 11) * 60.0 - 30.0,
        y: scattered(row, 12) * 60.0 - 30.0,
    }
}

#[test]
fn rows_find_exactly_the_neighbours_in_reach_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .parameters(Sight { reach: 2.0 })
        .populate::<Boid>(BOIDS, |boids, row| boids.set_position(row, perch(row)))
        .step(look_around);
    let mut world = builder.open(1)?;
    for reach in [2.0f32, 0.7, 5.5] {
        world.tune(Sight { reach });
        world.run(1)?;
        let boids = world.read::<Boid>()?;
        (0..BOIDS).for_each(|row| {
            let offsets = (0..BOIDS)
                .filter(|&other| other != row)
                .map(|other| perch(other) - perch(row))
                .filter(|offset| offset.x * offset.x + offset.y * offset.y <= reach * reach)
                .collect::<Vec<_>>();
            let pull = offsets
                .iter()
                .fold(Vec2::default(), |sum, &next| sum + next);
            let nearest = offsets
                .iter()
                .map(|offset| offset.x.hypot(offset.y))
                .fold(1000.0, f32::min);
            assert_eq!(boids.crowd(row) as usize, offsets.len(), "{row} at {reach}");
            assert!(close(boids.nearest(row), nearest), "{row} at {reach}");
            assert!(close(boids.pull(row).x, pull.x), "{row} at {reach}");
            assert!(close(boids.pull(row).y, pull.y), "{row} at {reach}");
        });
    }
    Ok(())
}

#[table]
pub struct Star {
    #[sight(1.5)]
    place: Vec3,
}

#[table]
pub struct Probe {
    place: Vec3,
    seen: u32,
}

#[system(over = Probe)]
fn count_stars(mut probe: ProbeRow, stars: Near<star::place>) {
    let mut seen = 0u32;
    for _star in stars.within(probe.place(), 1.5f32) {
        seen += 1;
    }
    probe.set_seen(seen);
}

#[test]
fn rows_of_one_table_search_another_in_space_on_gpu() -> Result<()> {
    let place = |row: usize, salt: u32| Vec3 {
        x: scattered(row, salt) * 12.0 - 6.0,
        y: scattered(row, salt + 1) * 12.0 - 6.0,
        z: scattered(row, salt + 2) * 12.0 - 6.0,
    };
    let (stars, probes) = (3000, 400);
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Star>(stars, move |stars, row| {
            stars.set_place(row, place(row, 21))
        })
        .populate::<Probe>(probes, move |probes, row| {
            probes.set_place(row, place(row, 31))
        })
        .step(count_stars);
    let mut world = builder.open(1)?;
    world.run(1)?;
    let counted = world.read::<Probe>()?;
    let expected = |probe: usize| {
        (0..stars)
            .map(|star| place(star, 21) - place(probe, 31))
            .filter(|gap| gap.x * gap.x + gap.y * gap.y + gap.z * gap.z <= 2.25)
            .count()
    };
    (0..probes).for_each(|probe| {
        assert_eq!(
            counted.seen(probe) as usize,
            expected(probe),
            "probe {probe}"
        );
    });
    assert!((0..probes).any(|probe| expected(probe) > 3));
    Ok(())
}

#[table]
pub struct Person {
    wealth: u64,
    height: f32,
    age: u32,
    sick: bool,
    share: f32,
    oldest: u32,
    ill: u64,
    tallest: f32,
    shortest: f32,
    poorest: u64,
}

#[system(over = Person)]
fn compare(
    mut person: PersonRow,
    wealth: Overall<person::wealth>,
    height: Overall<person::height>,
    age: Overall<person::age>,
    sick: Overall<person::sick>,
) {
    person.set_share(height.mean);
    person.set_oldest(age.most);
    person.set_ill(sick.sum);
    person.set_tallest(height.most);
    person.set_shortest(height.least);
    person.set_poorest(wealth.least);
    person.set_wealth(wealth.sum);
}

#[test]
fn totals_describe_the_whole_table_before_the_step_on_gpu() -> Result<()> {
    for people in [1usize, 700, 150_000] {
        let wealth = |row: usize| (1u64 << 33) + (row as u64 * 7919) % 10_007;
        let height = |row: usize| 1.4 + scattered(row, 3) * 0.6;
        let age = |row: usize| (row * 31 % 97) as u32;
        let sick = |row: usize| row.is_multiple_of(13);
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Person>(people, move |persons, row| {
                persons.set_wealth(row, wealth(row));
                persons.set_height(row, height(row));
                persons.set_age(row, age(row));
                persons.set_sick(row, sick(row));
            })
            .step(compare);
        let mut world = builder.open(1)?;
        world.run(1)?;
        let persons = world.read::<Person>()?;
        let all = || 0..people;
        let mean = all().map(|row| f64::from(height(row))).sum::<f64>() / people as f64;
        [0, people / 2, people - 1].into_iter().for_each(|row| {
            assert_eq!(persons.wealth(row), all().map(wealth).sum::<u64>());
            assert_eq!(Some(persons.poorest(row)), all().map(wealth).min());
            assert_eq!(Some(persons.oldest(row)), all().map(age).max());
            assert_eq!(
                persons.ill(row),
                all().filter(|&row| sick(row)).count() as u64
            );
            assert!(close(persons.share(row), mean as f32));
            assert_eq!(persons.tallest(row), all().map(height).fold(0.0, f32::max));
            assert_eq!(persons.shortest(row), all().map(height).fold(9.0, f32::min));
        });
    }
    Ok(())
}

pub struct Overdrawn;

impl Fault for Overdrawn {}

pub struct Money;

impl Quantity for Money {
    const NAME: &'static str = "money";
}

#[table]
pub struct Account {
    #[policy(Conserved<Money>)]
    #[underflow(Overdrawn)]
    balance: u64,
    #[policy(Reset<Daily>)]
    #[policy(Consumes<Money>)]
    spent: u64,
    owner: Ref<Saver>,
    rank: u32,
}

#[table]
pub struct Saver {
    thrift: u32,
    accounts: u32,
}

#[system(over = Account)]
fn spend(mut account: AccountRow, clock: Clock) {
    let amount = 1u64 + u64::cast_from(clock.day() % 3);
    account.sub_balance(amount);
    account.add_spent(amount);
}

#[system(over = Account)]
fn rank(mut account: AccountRow, savers: Savers) {
    account.set_rank(savers.at(account.owner()).thrift());
}

#[system(over = Saver)]
fn count_accounts(mut saver: SaverRow, held: Partition<account::owner>) {
    saver.set_accounts(held.count(saver.id().row()));
}

#[system(over = Account)]
fn follow_leader(mut account: AccountRow, accounts: Accounts, ranked: SortedBy<account::rank>) {
    let leader = ranked.nth(0u32);
    account.set_rank(accounts.at(leader).rank() + 1);
}

fn touched(touches: &[Touch]) -> Vec<(&'static str, Reach)> {
    touches
        .iter()
        .map(|touch| (touch.column.name, touch.reach))
        .collect()
}

#[test]
fn the_engine_learns_what_a_system_touches_by_tracing_it() {
    let spending = spend.spec();
    assert_eq!(touched(&spending.reads), []);
    assert_eq!(
        touched(&spending.writes),
        [("balance", Reach::Own), ("spent", Reach::Own)]
    );
    assert!(spending.faults.contains(&FaultId::of::<Overdrawn>()));
    assert!(
        !spending
            .faults
            .contains(&FaultId::of::<ArithmeticUnderflow>())
    );
    let ranking = rank.spec();
    assert_eq!(
        touched(&ranking.reads),
        [("owner", Reach::Own), ("thrift", Reach::Any)]
    );
    assert_eq!(touched(&ranking.writes), [("rank", Reach::Own)]);
    assert!(ranking.past.is_empty());
    assert_eq!(count_accounts.spec().indexes.len(), 1);
    assert_ne!(look_around.spec().walk(), Walk::InOrder);
    assert_eq!(count_stars.spec().walk(), Walk::InOrder);
    let following = follow_leader.spec();
    assert_eq!(following.past, [account::rank::ID]);
    assert_eq!(touched(&following.reads), [("rank", Reach::Any)]);
    let living = live.spec();
    assert_eq!(living.past, [patch::alive::ID]);
    assert_eq!(
        touched(&living.writes),
        [("alive", Reach::Own), ("age", Reach::Own)]
    );
}

const ACCOUNTS: usize = 900;
const SAVERS: usize = 40;

fn bank(balance: u64) -> Result<World> {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Account>(ACCOUNTS, move |accounts, row| {
            accounts.set_balance(row, balance + row as u64 % 5);
            accounts.set_owner(row, (row * 7 % SAVERS) as u32);
        })
        .populate::<Saver>(SAVERS, |savers, row| savers.set_thrift(row, row as u32 * 3))
        .step(spend)
        .step(rank)
        .step(count_accounts)
        .step(follow_leader);
    builder.open(1)
}

#[test]
fn strides_match_single_days_and_audit_each_of_them_on_gpu() -> Result<()> {
    let mut strided = bank(10_000)?;
    let mut daily = bank(10_000)?;
    strided.run(130)?;
    (0..130).try_for_each(|_| daily.advance().map(|_| ()))?;
    assert_eq!(strided.digest()?, daily.digest()?);
    assert_eq!(strided.report, daily.report);
    assert_eq!(strided.report.day, 130);
    let accounts = strided.read::<Account>()?;
    let savers = strided.read::<Saver>()?;
    let spent = (0..130u64).map(|day| 1 + day % 3).sum::<u64>();
    (0..ACCOUNTS).for_each(|row| {
        assert_eq!(accounts.balance(row), 10_000 + row as u64 % 5 - spent);
        assert_eq!(accounts.rank(row), 1);
    });
    (0..SAVERS).for_each(|saver| {
        let held = (0..ACCOUNTS)
            .filter(|row| row * 7 % SAVERS == saver)
            .count();
        assert_eq!(savers.accounts(saver) as usize, held);
    });
    Ok(())
}

#[test]
fn a_fault_inside_a_stride_stops_at_its_own_day_on_gpu() -> Result<()> {
    let mut world = bank(60)?;
    let error = world.run(100).map(|_| ()).unwrap_err().to_string();
    assert_eq!(error, "day 30 raised Overdrawn");
    assert_eq!(world.moment.day, 30);
    let accounts = world.read::<Account>()?;
    (0..ACCOUNTS).for_each(|row| assert_eq!(accounts.balance(row), row as u64 % 5));
    Ok(())
}

#[states]
pub enum Mood {
    Calm,
    Upset,
    Furious,
}

#[table]
pub struct Voter {
    mood: Mood,
    patience: u32,
    upset: u32,
    calmest: bool,
}

#[system(over = Voter)]
fn change_mood(mut voter: VoterRow, moods: Census<voter::mood>) {
    voter.set_upset(moods.of(Mood::Upset));
    voter.set_calmest(voter.mood() == Mood::Calm);
    match voter.mood() {
        Mood::Calm => {
            if voter.patience() == 0 {
                voter.set_mood(Mood::Upset);
            }
        }
        Mood::Upset => voter.set_mood(Mood::Furious),
        Mood::Furious => {}
    }
    if voter.patience() > 0 {
        voter.sub_patience(1);
    }
}

#[test]
fn plain_enums_drive_rows_through_their_states_on_gpu() -> Result<()> {
    for voters in [5usize, 90_000] {
        let patience = |row: usize| (row % 4) as u32;
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Voter>(voters, move |crowd, row| {
                crowd.set_patience(row, patience(row));
            })
            .step(change_mood);
        let mut world = builder.open(1)?;
        for day in 0..6u32 {
            world.run(1)?;
            let crowd = world.read::<Voter>()?;
            let mood = |row: usize, day: u32| match day.checked_sub(patience(row)) {
                None | Some(0) => Mood::Calm,
                Some(1) => Mood::Upset,
                Some(_) => Mood::Furious,
            };
            let upset = (0..voters)
                .filter(|&row| mood(row, day) == Mood::Upset)
                .count();
            (0..voters).for_each(|row| {
                assert_eq!(crowd.mood(row), mood(row, day + 1), "voter {row} day {day}");
                assert_eq!(crowd.calmest(row), mood(row, day) == Mood::Calm);
                assert_eq!(crowd.upset(row) as usize, upset);
            });
        }
    }
    Ok(())
}

pub struct Grass;

impl Quantity for Grass {
    const NAME: &'static str = "grass";
}

#[table]
pub struct Meadow {
    #[policy(Conserved<Grass>)]
    grass: u64,
    dung: u64,
}

#[table]
pub struct Sheep {
    #[policy(Conserved<Grass>)]
    eaten: u64,
}

#[record]
pub struct Bite {
    sheep: Unique<Sheep>,
    meadow: Ref<Meadow>,
    wanted: u64,
}

#[system(over = Sheep)]
fn graze(sheep: SheepRow, meadows: Meadows, mut bites: Emit<Bite>) {
    bites.emit(Bite {
        sheep: sheep.own(),
        meadow: Ref::<Meadow>::new(sheep.id().row() % meadows.count()),
        wanted: 3u64,
    });
}

#[system(over = Stream<Bite>)]
fn swallow(bite: Granted<Bite>, flock: Sheeps) {
    let mut sheep = flock.claim(bite.request.sheep);
    sheep.add_eaten(crate::table::native(bite.granted));
}

#[test]
fn traced_systems_share_out_what_many_rows_want_on_gpu() -> Result<()> {
    let (meadows, sheep) = (7usize, 100usize);
    let grass = |meadow: usize| meadow as u64 * 9;
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Meadow>(meadows, move |fields, row| {
            fields.set_grass(row, grass(row))
        })
        .populate::<Sheep>(sheep, |_, _| {});
    builder.schedule().stage(
        "graze",
        Pipeline::<Bite>::from(graze)
            .allocate(Allocating::against::<bite::meadow, meadow::grass>().asking::<bite::wanted>())
            .fill(swallow),
    );
    let mut world = builder.open(1)?;
    world.run(1)?;
    let flock = world.read::<Sheep>()?;
    let fields = world.read::<Meadow>()?;
    (0..meadows).for_each(|meadow| {
        let eaten = (meadow..sheep)
            .step_by(meadows)
            .map(|row| flock.eaten(row))
            .sum::<u64>();
        let wanted = (meadow..sheep).step_by(meadows).count() as u64 * 3;
        assert_eq!(eaten, wanted.min(grass(meadow)));
        assert_eq!(fields.grass(meadow), grass(meadow) - eaten);
    });
    Ok(())
}

#[test]
fn a_step_that_emits_without_a_reader_is_refused() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Meadow>(1, |_, _| {})
        .populate::<Sheep>(1, |_, _| {})
        .step(graze);
    let error = builder.open(1).map(|_| ()).unwrap_err().to_string();
    assert_eq!(
        error,
        "graze emits Bite, but nothing reads it; start a Pipeline from graze"
    );
    Ok(())
}

#[system(over = Saver)]
fn save_more(mut saver: SaverRow) {
    saver.add_thrift(1);
}

#[system(over = Account)]
fn promote(mut account: AccountRow) {
    account.add_rank(2);
}

#[test]
fn traced_steps_share_a_pass_unless_one_reads_what_another_changes() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Account>(ACCOUNTS, |_, _| {})
        .populate::<Saver>(SAVERS, |_, _| {})
        .step(spend)
        .step(promote)
        .step(save_more)
        .step(rank);
    let world = builder.build(bad_econ_compute::testing::device(64)?, 1)?;
    let groups = world.schedule().map(|schedule| schedule.groups());
    assert_eq!(
        groups.unwrap_or_default(),
        [vec!["spend", "promote"], vec!["save_more"], vec!["rank"]]
    );
    Ok(())
}

#[record]
pub struct Dropping {
    meadow: Ref<Meadow>,
    amount: u64,
}

#[system(over = Sheep)]
fn fertilise(sheep: SheepRow, meadows: Meadows, mut droppings: Emit<Dropping>) {
    droppings.emit(Dropping {
        meadow: Ref::<Meadow>::new(sheep.id().row() % meadows.count()),
        amount: u64::cast_from(sheep.id().row()),
    });
}

#[test]
fn rows_add_to_other_rows_through_a_pipeline_on_gpu() -> Result<()> {
    let (meadows, sheep) = (7usize, 1000usize);
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Meadow>(meadows, |_, _| {})
        .populate::<Sheep>(sheep, |_, _| {});
    builder.schedule().stage(
        "fertilise",
        Pipeline::<Dropping>::from(fertilise)
            .scatter::<dropping::meadow, dropping::amount, meadow::dung>(Posting::Credit),
    );
    let mut world = builder.open(1)?;
    world.run(3)?;
    let fields = world.read::<Meadow>()?;
    (0..meadows).for_each(|meadow| {
        let daily = (meadow..sheep).step_by(meadows).sum::<usize>() as u64;
        assert_eq!(fields.dung(meadow), 3 * daily);
    });
    Ok(())
}

#[test]
fn decimal_steps_repeat_exactly_on_gpu() -> Result<()> {
    let digest = || {
        let mut builder = WorldBuilder::default();
        builder
            .parameters(Sight { reach: 3.0 })
            .populate::<Boid>(BOIDS, |boids, row| boids.set_position(row, perch(row)))
            .step(look_around)
            .step(drift);
        let mut world = builder.open(1)?;
        world.run(25)?;
        world.digest()
    };
    assert_eq!(digest()?, digest()?);
    Ok(())
}

#[system(over = Boid)]
fn drift(mut boid: BoidRow) {
    let pull = boid.pull();
    boid.add_position(pull * 0.01);
}

#[table]
pub struct Giver {
    spread: u32,
    amount: f32,
    wish: Ref<Taker>,
}

#[table(narrow)]
pub struct Taker {
    count: u32,
    most: u32,
    wide: u64,
    signed: i32,
    touched: bool,
    warmth: f32,
    push: Vec2,
    chosen: Option<Ref<Giver>>,
}

#[system(over = Giver)]
fn hand_out(
    giver: GiverRow,
    takers: Takers,
    mut count: Give<taker::count>,
    mut most: Raise<taker::most>,
    mut wide: Give<taker::wide>,
    mut signed: Give<taker::signed>,
    mut touched: Give<taker::touched>,
    mut warmth: Give<taker::warmth>,
    mut push: Give<taker::push>,
) {
    let row = giver.id().row();
    for at in 0..giver.spread() {
        let to = Ref::<Taker>::new((row * 31 + at * 7) % takers.count());
        count.give(to, at + 1);
        most.raise(to, row * 13 % comptime!(LEVELS));
        wide.give(to, 3_000_000_000u64 + u64::cast_from(row));
        signed.give(to, i32::cast_from(row % 5) - 3);
        touched.give(to, row.is_multiple_of(2));
        warmth.give(to, giver.amount());
        push.give(to, Vec2::new(giver.amount() * 0.001, -giver.amount()));
    }
}

#[system(over = Giver)]
fn compete(giver: GiverRow, mut chosen: Claim<taker::chosen>) {
    chosen.claim(giver.wish());
}

#[system(over = Taker)]
fn misclaim(taker: TakerRow, mut chosen: Claim<taker::chosen>) {
    chosen.claim(taker.id());
}

const GIVERS: usize = 20_000;
const TAKERS: usize = 900;
const LEVELS: u32 = 5_000;

fn offered(row: usize) -> f32 {
    (scattered(row, 41) - 0.5) * 10f32.powi((row % 9) as i32 - 4)
}

fn wished(row: usize) -> usize {
    row * row % (TAKERS - 50)
}

fn charity() -> WorldBuilder {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Giver>(GIVERS, |givers, row| {
            givers.set_spread(row, row as u32 % 4);
            givers.set_amount(row, offered(row));
            givers.set_wish(row, wished(row) as u32);
        })
        .populate::<Taker>(TAKERS, |takers, row| {
            takers.set_count(row, row as u32);
            takers.set_most(row, LEVELS / 2);
            takers.set_signed(row, -5);
            takers.set_warmth(row, 0.5);
        });
    builder
}

#[test]
fn rows_give_to_any_number_of_other_rows_at_once_on_gpu() -> Result<()> {
    let mut builder = charity();
    builder.step(hand_out);
    let mut world = builder.open(1)?;
    world.run(1)?;
    let takers = world.read::<Taker>()?;
    let mut given = vec![Vec::new(); TAKERS];
    (0..GIVERS).for_each(|row| {
        (0..row % 4).for_each(|at| given[(row * 31 + at * 7) % TAKERS].push([row, at]));
    });
    given.iter().enumerate().for_each(|(taker, given)| {
        let sum = |part: fn(usize, usize) -> i64| {
            given.iter().map(|&[row, at]| part(row, at)).sum::<i64>()
        };
        let warmth = given
            .iter()
            .map(|&[row, _]| f64::from(offered(row)))
            .sum::<f64>();
        let near = |actual: f32, expected: f64, scale: f64| {
            let error = (f64::from(actual) - expected).abs();
            assert!(
                error <= 2e-6 * scale,
                "taker {taker}: {actual} for {expected}"
            );
        };
        assert_eq!(
            i64::from(takers.count(taker)),
            taker as i64 + sum(|_, at| at as i64 + 1)
        );
        assert_eq!(
            Some(takers.most(taker)),
            given
                .iter()
                .map(|&[row, _]| row as u32 * 13 % LEVELS)
                .chain([LEVELS / 2])
                .max()
        );
        assert_eq!(
            takers.wide(taker) as i64,
            sum(|row, _| 3_000_000_000 + row as i64)
        );
        assert_eq!(
            i64::from(takers.signed(taker)),
            sum(|row, _| row as i64 % 5 - 3) - 5
        );
        assert_eq!(
            takers.touched(taker),
            given.iter().any(|&[row, _]| row.is_multiple_of(2))
        );
        near(takers.warmth(taker), 0.5 + warmth, warmth.abs().max(1.0));
        near(takers.push(taker).x, warmth * 0.001, warmth.abs().max(1.0));
        near(takers.push(taker).y, -warmth, warmth.abs().max(1.0));
    });
    Ok(())
}

#[test]
fn one_fair_winner_takes_each_claimed_row_on_gpu() -> Result<()> {
    let mut builder = charity();
    builder.step(compete);
    let mut world = builder.open(1)?;
    let wishes = (0..GIVERS).fold(vec![Vec::new(); TAKERS], |mut wishes, row| {
        wishes[wished(row)].push(row);
        wishes
    });
    let crowded = (0..TAKERS)
        .max_by_key(|&taker| wishes[taker].len())
        .unwrap_or_default();
    let mut ranks = Vec::new();
    for _ in 0..300 {
        world.run(1)?;
        let takers = world.read::<Taker>()?;
        (0..TAKERS).for_each(|taker| match takers.chosen(taker) {
            Some(winner) => assert!(wishes[taker].contains(&(winner as usize)), "{taker}"),
            None => assert!(wishes[taker].is_empty(), "{taker}"),
        });
        let winner = takers.chosen(crowded).map(|winner| winner as usize);
        ranks.extend(wishes[crowded].iter().position(|&row| Some(row) == winner));
    }
    let contenders = wishes[crowded].len();
    let mean = ranks.iter().sum::<usize>() as f64 / ranks.len() as f64 / contenders as f64;
    assert!(contenders > 20, "{contenders}");
    assert!((0.42..0.58).contains(&mean), "winners lean to {mean}");
    Ok(())
}

#[test]
fn a_claim_by_the_wrong_table_is_refused() {
    let mut builder = charity();
    builder.step(misclaim);
    let error = builder.open(1).map(|_| ()).unwrap_err().to_string();
    assert_eq!(
        error,
        "misclaim claims Taker::chosen, which holds a Giver, so it must run over Giver"
    );
}

#[table]
pub struct Stall {
    #[policy(Reset<Daily>)]
    takings: u32,
    heard: u64,
    later: u64,
}

#[system(over = Stall)]
fn listen(mut stall: StallRow, takings: Overall<stall::takings>) {
    stall.set_heard(takings.sum);
}

#[system(over = Stall)]
fn sell(mut stall: StallRow) {
    stall.add_takings(2);
}

#[system(over = Stall)]
fn listen_later(mut stall: StallRow, takings: Overall<stall::takings>) {
    stall.set_later(takings.sum);
}

#[test]
fn totals_forget_a_column_when_the_day_resets_it_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .populate::<Stall>(70, |_, _| {})
        .step(listen)
        .step(sell)
        .step(listen_later);
    let mut world = builder.open(1)?;
    for days in [1, 2, 5] {
        world.run(days)?;
        let stalls = world.read::<Stall>()?;
        assert!((0..70).all(|row| stalls.heard(row) == 0 && stalls.later(row) == 140));
    }
    Ok(())
}

#[table]
pub struct Cell {
    heat: u32,
    glow: u32,
}

#[system(over = Cell)]
fn spread(mut cell: CellRow, cells: Cells) {
    let mut heat = cell.heat();
    for other in cells.adjacent(cell.id()) {
        heat += cells.at(other).heat();
    }
    if !cell.id().row().is_multiple_of(5) {
        cell.set_heat(heat % 1009);
    }
}

#[system(over = Cell)]
fn smooth(mut cell: CellRow, cells: Cells) {
    let mut glow = 0u32;
    for other in cells.around(cell.id()) {
        glow += cells.at(other).glow() + cells.at(other).heat();
    }
    cell.set_glow(glow % 997);
}

#[system(over = Cell)]
fn ignite(mut cell: CellRow, clock: Clock) {
    if cell.id().row() % 97 == clock.day() % 97 {
        cell.add_heat(13);
    }
}

#[derive(Clone, Copy)]
enum Meddling {
    None,
    Igniting,
}

#[test]
fn neighbours_stay_one_step_behind_whatever_else_writes_them_on_gpu() -> Result<()> {
    let shape = LatticeShape::new(19, 31);
    let (width, height, rows) = (shape.width(), shape.height(), shape.rows());
    let opening = |row: usize| (row * 37 % 11) as u32;
    for meddling in [Meddling::None, Meddling::Igniting] {
        let mut builder = WorldBuilder::default();
        builder
            .lattice::<Cell>(shape, move |cells, row| cells.set_heat(row, opening(row)))
            .step(spread)
            .step(smooth);
        match meddling {
            Meddling::None => {}
            Meddling::Igniting => {
                builder.step(ignite);
            }
        }
        let mut world = builder.open(1)?;
        let mut heat = (0..rows).map(opening).collect::<Vec<_>>();
        let mut glow = vec![0u32; rows];
        for day in 0..12usize {
            world.run(1)?;
            let at = |row: usize, right: usize, down: usize| {
                let x = (row % width + width + right - 1) % width;
                let y = (row / width + height + down - 1) % height;
                y * width + x
            };
            let warmed = (0..rows)
                .map(|row| {
                    let near = [[1, 0], [0, 1], [2, 1], [1, 2]]
                        .map(|[right, down]| heat[at(row, right, down)]);
                    match row % 5 {
                        0 => heat[row],
                        _ => (heat[row] + near.iter().sum::<u32>()) % 1009,
                    }
                })
                .collect::<Vec<_>>();
            heat = warmed;
            glow = (0..rows)
                .map(|row| {
                    (0..9)
                        .filter(|&step| step != 4)
                        .map(|step| at(row, step % 3, step / 3))
                        .map(|other| glow[other] + heat[other])
                        .sum::<u32>()
                        % 997
                })
                .collect();
            if let Meddling::Igniting = meddling {
                (0..rows)
                    .filter(|row| row % 97 == day % 97)
                    .for_each(|row| heat[row] += 13);
            }
            let cells = world.read::<Cell>()?;
            (0..rows).for_each(|row| {
                assert_eq!(cells.heat(row), heat[row], "heat {row} day {day}");
                assert_eq!(cells.glow(row), glow[row], "glow {row} day {day}");
            });
        }
    }
    Ok(())
}

fn flock(device: Device) -> Result<World> {
    let mut builder = WorldBuilder::default();
    builder
        .parameters(Sight { reach: 2.0 })
        .populate::<Boid>(BOIDS, |boids, row| boids.set_position(row, perch(row)))
        .step(look_around);
    let mut world = builder.build(device, 1)?;
    world.open()?;
    Ok(world)
}

fn profiled(device: Device) -> Result<()> {
    const DAYS: u32 = 3;
    let mut plain = flock(device.clone())?;
    let mut watched = flock(device)?;
    plain.run(DAYS)?;
    let profile = DayProfile::of(&mut watched, |world| world.run(DAYS).map(|_| ()))?;
    println!("{}\n{profile}", watched.device.name);
    let crowds = |world: &World| {
        world
            .read::<Boid>()
            .map(|boids| (0..BOIDS).map(|row| boids.crowd(row)).collect::<Vec<_>>())
    };
    assert_eq!(crowds(&plain)?, crowds(&watched)?);
    assert_eq!(profile.trace.traced.lost, 0);
    assert!(profile.trace.clock.doubt() < 1_000_000);
    let looks = profile
        .launched
        .iter()
        .filter(|launch| launch.system.contains("look_around"))
        .collect::<Vec<_>>();
    assert_eq!(looks.len(), DAYS as usize);
    assert!(looks.iter().all(|launch| launch.rows == Some(BOIDS)));
    let days = looks
        .iter()
        .filter_map(|launch| launch.place.named(Scope::Day));
    assert_eq!(days.collect::<Vec<_>>(), ["day 1", "day 2", "day 3"]);
    assert!(profile.launched.iter().all(|launch| {
        launch.ran.nanoseconds() > 0 && launch.groups.is_some_and(|groups| groups > 0)
    }));
    assert_eq!(
        profile.busy.nanoseconds() + profile.idle(),
        profile.whole.nanoseconds()
    );
    Ok(())
}

#[test]
fn a_profile_covers_every_launch_and_changes_nothing_on_gpu() -> Result<()> {
    profiled(Device::shared()?)
}

#[test]
fn a_profile_through_wgpu_covers_every_launch_too_on_gpu() -> Result<()> {
    profiled(Device::portable(64)?)
}
