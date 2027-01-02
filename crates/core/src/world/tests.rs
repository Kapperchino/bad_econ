use super::*;
use crate::model::prelude::*;
use crate::{
    Ticks, extension,
    fault::{ArithmeticOverflow, Fault, FaultId, Faults},
    filter,
    groups::Ranks,
    index::Partition,
    list::{List, ListMany, Listed, Listing, Packed},
    operator::{Clearing, Posting, Side, Terms, Trade, join},
    parameters,
    pipeline::{Allocating, KeyWidth, Pipeline},
    play::Play,
    policy::{Conserved, Consumes, Daily, Metric, Observed, Produces, Quantity, Reset},
    proof::{advance, allocate, cover, reserve_shifts},
    record, relation,
    schedule::{Cadence, ConflictRule, HostStage, Schedule, Series, StageAccess, tiled},
    stream::{Counts, Emit, FieldSpan, Granted, Records, StreamStore},
    system,
    system::{Clock, Config, Constant, Draw, Group, Purpose, Res, ResMut, Resource, System},
    table,
    table::{At, ColumnMarker, Extents, Key, KeyCount, Link, Ref, Table, TableName, Unique},
    tally::{Columns, Enter, Fill, Post, Roll as Rolled, Shares, Sheet, Sums, Tally},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::device::MAX_WORKGROUP_SIZE,
    parallel::{Reduction, reduction::Folded},
    storage::{
        codes::Code,
        flags::FaultFlags,
        layout::decode,
        tiles::Words,
        words::{lt, native, ticks, times, zero},
    },
    system::{
        AccessScope, AsBufferArg, Members, RowId, SystemParam, Tiling, Unit, View, touch_read,
        touch_write,
    },
    testing::{device, physical_lane},
};
use std::sync::Arc;

pub struct Cash;
pub struct Bread;
pub struct Wealth;
pub struct Wander;
pub struct Famine;

impl Quantity for Cash {
    const NAME: &'static str = "cash";
}

impl Quantity for Bread {
    const NAME: &'static str = "bread";
}

impl Metric for Wealth {
    const NAME: &'static str = "wealth";
}

impl Purpose for Wander {
    const NAME: &'static str = "wander";
}

impl Fault for Famine {}

#[table(spare_percent = 10)]
pub struct Household {
    #[opening]
    #[policy(Conserved<Cash>)]
    #[policy(Observed<Wealth>)]
    cash: Ticks,
    #[opening]
    #[policy(Conserved<Bread>)]
    bread: Ticks,
    #[policy(Reset<Daily>)]
    #[policy(Consumes<Bread>)]
    eaten: Ticks,
    #[opening]
    employer: Option<Ref<Firm>>,
    staff: u32,
}

#[table]
pub struct Firm {
    #[opening]
    #[policy(Conserved<Cash>)]
    cash: Ticks,
    #[opening]
    #[policy(Conserved<Bread>)]
    stock: Ticks,
    #[policy(Reset<Daily>)]
    #[policy(Produces<Bread>)]
    baked: Ticks,
    #[opening]
    price: u32,
    #[opening]
    output: u32,
}

#[relation(Household -> Firm, max_per_source = 2)]
pub struct Shareholding {
    #[opening]
    shares: u32,
}

#[record]
pub struct Order {
    buyer: Unique<Household>,
    seller: Ref<Firm>,
    quantity: Ticks,
    priority: u32,
}

#[record]
pub struct Payment {
    seller: Ref<Firm>,
    amount: Ticks,
}

#[record]
pub struct Birth {
    parent: Ref<Household>,
}

#[system(over = Firm)]
#[access(reads(output), writes(stock, baked))]
fn bake(mut row: FirmRow) {
    let output = ticks(row.output(), 0);
    row.add_stock(output);
    row.add_baked(output);
}

#[system(over = Household)]
#[access(reads(cash, Firm::price))]
fn shop(row: HouseholdRow, firms: Firms, draw: Draw<Wander>, mut orders: Emit<Order>) {
    let seller = Ref::<Firm>::new(draw.below(0, firms.count()));
    let price = firms.at(seller).price();
    let cost = ticks(2 * price, 0);
    if !lt(row.cash(), cost) {
        orders.emit(Order {
            buyer: row.own(),
            seller,
            quantity: ticks(2, 0),
            priority: draw.word(1) >> 16,
        });
    }
}

#[system(over = Stream<Order>)]
#[access(reads(Firm::price), writes(Household::cash, Household::bread))]
fn settle(
    grant: Granted<Order>,
    households: Households,
    firms: Firms,
    mut payments: Emit<Payment>,
) {
    let price = firms.at(grant.request.seller).price();
    let amount = times(grant.granted, price).value;
    let mut buyer = households.claim(grant.request.buyer);
    buyer.sub_cash(amount);
    buyer.add_bread(grant.granted);
    payments.emit(Payment {
        seller: grant.request.seller,
        amount,
    });
}

#[system(over = Household)]
#[access(writes(bread, eaten))]
fn eat(mut row: HouseholdRow) {
    if !lt(row.bread(), ticks(1, 0)) {
        row.sub_bread(ticks(1, 0));
        row.add_eaten(ticks(1, 0));
    }
}

#[system(over = Household)]
#[access(reads(employer), writes(staff), index(Partition<household::employer>))]
fn count_colleagues(mut row: HouseholdRow, staff: Partition<household::employer>) {
    let employer = row.employer();
    let mut colleagues = 0u32;
    if employer.is_some() {
        colleagues = staff.count(employer.target().row());
    }
    row.set_staff(colleagues);
}

#[system(over = Firm)]
#[access(reads(output))]
fn close(row: FirmRow, mut closed: Emit<Despawn<Firm>>) {
    if row.output() == 0 {
        closed.emit(Despawn::<Firm>::new(row.id()));
    }
}

#[system(over = Household)]
#[access(reads(cash))]
fn bear(row: HouseholdRow, clock: Clock, mut births: Emit<Birth>) {
    if row.id().row() % 10 == clock.day() % 10 {
        births.emit(Birth { parent: row.id() });
    }
}

#[system(over = Stream<Birth>)]
#[access(writes(Household::staff, Household::employer))]
fn settle_child(birth: Birth, mut child: HouseholdRow, households: Households) {
    let employer = households.at(birth.parent).employer();
    child.set_employer(employer);
    child.set_staff(1000);
}

pub struct Economy;

impl Module for Economy {
    fn build(world: &mut WorldBuilder) {
        world
            .table::<Household>()
            .table::<Firm>()
            .table::<Shareholding>()
            .fault::<Famine>();
        world
            .schedule()
            .stage("bake", bake)
            .stage(
                "market",
                Pipeline::<Order>::from(shop)
                    .allocate(
                        Allocating::against::<order::seller, firm::stock>()
                            .asking::<order::quantity>()
                            .order_by::<order::priority>(16),
                    )
                    .then::<_, Payment>(settle)
                    .scatter::<payment::seller, payment::amount, firm::cash>(
                        crate::operator::Posting::Credit,
                    ),
            )
            .after("bake")
            .before("eat")
            .stage("eat", eat)
            .stage("count_colleagues", count_colleagues);
        world.despawn::<Firm>(Pipeline::from(close));
        world.spawn::<Household, Birth, _>(Pipeline::from(bear), settle_child);
    }
}

const HOUSEHOLDS: usize = 1000;
const FIRMS: usize = 24;

fn open(builder: WorldBuilder) -> Result<World> {
    let mut world = builder.build(device(64)?, 99)?;
    let mut households = world.empty::<Household, HouseholdMirror>();
    (0..HOUSEHOLDS).for_each(|row| {
        households.set_cash(row, 100 + row as u64 % 50);
        households.set_employer(row, (row % 7 != 0).then_some((row % FIRMS) as u32));
    });
    world.upload::<Household>(&households.cells);
    let mut firms = world.empty::<Firm, FirmMirror>();
    (0..FIRMS).for_each(|row| {
        firms.set_price(row, 3 + row as u32 % 4);
        firms.set_output(row, 50);
        firms.set_stock(row, 5);
    });
    world.upload::<Firm>(&firms.cells);
    let mut shares = world.empty::<Shareholding, ShareholdingMirror>();
    (0..HOUSEHOLDS).for_each(|row| {
        shares.set_source(row, Some(row as u32));
        shares.set_target(row, Some((row % FIRMS) as u32));
        shares.set_shares(row, row as u32);
    });
    world.upload::<Shareholding>(&shares.cells);
    world.open()?;
    Ok(world)
}

fn economy() -> WorldBuilder {
    let mut builder = WorldBuilder::default();
    builder
        .module::<Economy>()
        .rows::<Household>(HOUSEHOLDS)
        .rows::<Firm>(FIRMS)
        .rows::<Shareholding>(HOUSEHOLDS);
    builder
}

#[test]
fn days_conserve_quantities_and_repeat_exactly_on_gpu() -> Result<()> {
    let run = || -> Result<(String, DayReport)> {
        let mut world = open(economy())?;
        (0..5).try_for_each(|_| world.advance().map(|_| ()))?;
        let report = world.report.clone();
        Ok((world.digest()?, report))
    };
    let (digest, report) = run()?;
    assert_eq!(run()?, (digest, report.clone()));
    assert_eq!(report.day, 5);
    let opening = (0..HOUSEHOLDS as u64)
        .map(|row| 100 + row % 50)
        .sum::<u64>();
    let cash = report
        .totals
        .iter()
        .find(|total| total.quantity == "cash")
        .map(|total| total.held.clone());
    assert_eq!(cash, Some(vec![opening]));
    assert!(report.metrics["wealth"] < opening);
    Ok(())
}

fn one_ledger() -> WorldBuilder {
    let mut builder = economy();
    builder
        .stored_in::<Shareholding>("ledger")
        .stored_in::<Household>("ledger")
        .stored_in::<Firm>("ledger");
    builder
}

#[test]
fn tables_in_one_store_live_through_the_same_days_on_gpu() -> Result<()> {
    let lived = |mut builder: WorldBuilder| -> Result<(Vec<String>, String)> {
        builder
            .schedule()
            .stage("starve", starve)
            .after("count_colleagues");
        let mut world = open(builder)?;
        let days = (0..2)
            .map(|_| {
                world.advance()?;
                world.digest()
            })
            .collect::<Result<Vec<_>>>()?;
        assert!(world.advance().is_err());
        assert_eq!(Some(&world.digest()?), days.last());
        let mut resumed = open(economy())?;
        resumed.restore(&world.checkpoint()?)?;
        resumed.advance()?;
        Ok((days, resumed.digest()?))
    };
    assert_eq!(lived(one_ledger())?, lived(economy())?);
    Ok(())
}

#[test]
fn commits_add_and_remove_rows_and_rewrite_links_on_gpu() -> Result<()> {
    commits_change_rows(economy())?;
    commits_change_rows(one_ledger())
}

fn commits_change_rows(builder: WorldBuilder) -> Result<()> {
    let mut world = open(builder)?;
    let mut firms = world.download::<Firm, FirmMirror>()?;
    [3, 10].into_iter().for_each(|closed| {
        firms.set_output(closed, 0);
        firms.set_stock(closed, 0);
    });
    world.upload::<Firm>(&firms.cells);
    world.open()?;
    world.advance()?;
    let place = |firm: usize| {
        (![3, 10].contains(&firm))
            .then(|| (firm - [3, 10].into_iter().filter(|&closed| closed < firm).count()) as u32)
    };
    let households = world.download::<Household, HouseholdMirror>()?;
    assert_eq!(world.table("Firm").rows, FIRMS - 2);
    assert_eq!(world.table("Household").rows, HOUSEHOLDS + HOUSEHOLDS / 10);
    let employer = |row: usize| match row % 7 {
        0 => None,
        _ => place(row % FIRMS),
    };
    (0..HOUSEHOLDS).for_each(|row| assert_eq!(households.employer(row), employer(row)));
    (0..HOUSEHOLDS / 10).for_each(|child| {
        assert_eq!(households.staff(HOUSEHOLDS + child), 1000);
        assert_eq!(
            households.employer(HOUSEHOLDS + child),
            employer(child * 10)
        );
    });
    let shares = world.download::<Shareholding, ShareholdingMirror>()?;
    let kept = (0..HOUSEHOLDS)
        .filter(|row| place(row % FIRMS).is_some())
        .collect::<Vec<_>>();
    assert_eq!(world.table("Shareholding").rows, kept.len());
    kept.iter().enumerate().for_each(|(at, &row)| {
        assert_eq!(shares.source(at), Some(row as u32));
        assert_eq!(shares.target(at), place(row % FIRMS));
        assert_eq!(shares.shares(at), row as u32);
    });
    world.advance()?;
    Ok(())
}

#[system(over = Household)]
#[access(writes(staff), faults(Famine))]
fn starve(mut row: HouseholdRow, clock: Clock, mut faults: crate::fault::Faults) {
    row.set_staff(7);
    faults.raise(
        const { crate::fault::FaultId::of::<Famine>() },
        clock.day() == 2 && row.id().row() == 5,
    );
}

#[test]
fn a_fault_restores_the_last_audited_day_on_gpu() -> Result<()> {
    let mut builder = economy();
    builder
        .schedule()
        .stage("starve", starve)
        .after("count_colleagues");
    let mut world = open(builder)?;
    world.advance()?;
    world.advance()?;
    let before = (world.digest()?, world.report.clone());
    let error = world.advance().unwrap_err().to_string();
    assert_eq!(error, "day 2 raised Famine");
    assert_eq!((world.digest()?, world.report.clone()), before);
    assert_eq!(world.moment.day, 2);
    Ok(())
}

#[test]
fn checkpoints_resume_exactly_and_reject_other_schemas_on_gpu() -> Result<()> {
    let mut world = open(economy())?;
    world.advance()?;
    let checkpoint: Checkpoint =
        serde_json::from_slice(&serde_json::to_vec(&world.checkpoint()?)?)?;
    world.advance()?;
    let mut resumed = open(economy())?;
    resumed.restore(&checkpoint)?;
    resumed.advance()?;
    assert_eq!(resumed.digest()?, world.digest()?);
    let mut extended = economy();
    extended.module::<Credit>();
    assert!(open(extended)?.restore(&checkpoint).is_err());
    Ok(())
}

#[extension(Household)]
pub struct Debts {
    #[opening]
    #[policy(Conserved<Cash>)]
    savings: Ticks,
    missed: u32,
}

#[system(over = Household)]
#[access(writes(cash, Debts::savings, Debts::missed))]
fn save(mut row: HouseholdRow, mut debts: DebtsRow) {
    let saved = select(lt(row.cash(), ticks(10, 0)), zero(), ticks(10, 0));
    row.sub_cash(saved);
    debts.add_savings(saved);
    debts.set_missed(1);
}

pub struct Credit;

impl Module for Credit {
    fn build(world: &mut WorldBuilder) {
        world.extend::<Debts>();
        world
            .schedule()
            .stage("save", save)
            .every(Cadence::EveryDays(2))
            .after("market");
    }
}

#[test]
fn a_new_module_joins_the_audit_without_touching_others_on_gpu() -> Result<()> {
    let mut builder = economy();
    builder.module::<Credit>();
    let mut world = open(builder)?;
    world.advance()?;
    world.advance()?;
    let schedule = world.schedule().map(|schedule| schedule.explain());
    let schedule = schedule.unwrap_or_default();
    assert!(
        schedule.contains("save after market: declared"),
        "{schedule}"
    );
    assert!(
        schedule.contains("eat after market: declared"),
        "{schedule}"
    );
    let savings = world.table("Household").download(&world.device)?;
    let saved = (0..HOUSEHOLDS).map(|row| savings.get::<debts::savings>(row, [0, 0]));
    assert!(saved.sum::<u64>() > 0);
    Ok(())
}

#[system(over = Household)]
#[access(writes(staff))]
fn recount(mut row: HouseholdRow) {
    row.set_staff(0);
}

#[system(over = Household)]
#[access(reads(staff), writes(employer))]
fn quit(mut row: HouseholdRow) {
    if row.staff() == 12 {
        row.set_employer(Link::<Firm>::none());
    }
}

fn scheduled(build: impl Fn(&mut WorldBuilder)) -> Result<World> {
    let mut builder = WorldBuilder::default();
    builder
        .table::<Household>()
        .table::<Firm>()
        .rows::<Household>(HOUSEHOLDS)
        .rows::<Firm>(FIRMS);
    build(&mut builder);
    builder.build(device(64)?, 1)
}

fn groups(world: &World) -> Vec<Vec<&'static str>> {
    world
        .schedule()
        .map(|schedule| schedule.groups())
        .unwrap_or_default()
}

fn refusal(world: Result<World>) -> String {
    world
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default()
}

#[test]
fn the_compiler_orders_fuses_and_refuses_schedules() -> Result<()> {
    let fused = scheduled(|world| {
        world
            .schedule()
            .stage("quit", quit)
            .stage("eat", eat)
            .stage("recount", recount);
    })?;
    assert_eq!(groups(&fused), [vec!["eat", "recount", "quit"]]);
    let crossing = scheduled(|world| {
        world
            .schedule()
            .stage("recount", recount)
            .stage("count_colleagues", count_colleagues)
            .after("recount")
            .stage("quit", quit)
            .after("count_colleagues");
    })?;
    assert_eq!(
        groups(&crossing),
        [vec!["recount", "count_colleagues"], vec!["quit"]]
    );
    let unordered = refusal(scheduled(|world| {
        world
            .schedule()
            .stage("recount", recount)
            .stage("count_colleagues", count_colleagues);
    }));
    assert_eq!(
        unordered,
        "recount and count_colleagues both write Household::staff; order them with .after() or \
         .before()"
    );
    scheduled(|world| {
        world
            .schedule()
            .resolve_conflicts(ConflictRule::Registration)
            .stage("recount", recount)
            .stage("count_colleagues", count_colleagues);
    })?;
    let cycle = refusal(scheduled(|world| {
        world
            .schedule()
            .stage("eat", eat)
            .after("bake")
            .stage("bake", bake)
            .after("eat");
    }));
    assert_eq!(cycle, "these stages wait for each other: eat, bake");
    let unwritten = refusal(scheduled(|world| {
        world.schedule().stage("quit", quit);
    }));
    assert!(unwritten.contains("reads Household::staff before anything writes it"));
    let host = scheduled(|world| {
        world
            .schedule()
            .stage("host", HostStage::new(StageAccess::default(), |_| Ok(())));
    })?;
    assert_eq!(groups(&host), [vec!["host"]]);
    Ok(())
}

#[system(over = Stream<Order>)]
#[access(reads(Firm::stock))]
fn look_elsewhere(grant: Granted<Order>, firms: Firms, mut orders: Emit<Order>) {
    let missing = bad_econ_compute::storage::words::minus(grant.request.quantity, grant.granted);
    if !lt(missing, ticks(1, 0)) {
        orders.emit(Order {
            buyer: grant.request.buyer,
            seller: Ref::<Firm>::new((grant.request.seller.row() + 1) % firms.count()),
            quantity: missing,
            priority: grant.request.priority,
        });
    }
}

#[system(over = Stream<Order>)]
#[access(writes(Household::bread))]
fn carry_home(grant: Granted<Order>, households: Households) {
    let mut buyer = households.claim(grant.request.buyer);
    buyer.add_bread(grant.granted);
}

#[test]
fn unfilled_orders_retry_until_every_shelf_is_empty_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        world.schedule().stage(
            "market",
            Pipeline::<Order>::from(shop).repeat(FIRMS as u32, |round| {
                round
                    .allocate(
                        Allocating::against::<order::seller, firm::stock>()
                            .asking::<order::quantity>()
                            .order_by::<order::priority>(16),
                    )
                    .fill(carry_home)
                    .then(look_elsewhere)
            }),
        );
    })?;
    let mut households = world.empty::<Household, HouseholdMirror>();
    (0..HOUSEHOLDS).for_each(|row| households.set_cash(row, 1000));
    world.upload::<Household>(&households.cells);
    let mut firms = world.empty::<Firm, FirmMirror>();
    (0..FIRMS).for_each(|row| {
        firms.set_stock(row, if row == 4 { 1501 } else { row as u64 });
        firms.set_price(row, 1);
    });
    world.upload::<Firm>(&firms.cells);
    world.open()?;
    let stocked = 1501 + (0..FIRMS as u64).sum::<u64>() - 4;
    world.advance()?;
    let households = world.download::<Household, HouseholdMirror>()?;
    let firms = world.download::<Firm, FirmMirror>()?;
    let carried = (0..HOUSEHOLDS)
        .map(|row| households.bread(row))
        .sum::<u64>();
    let left = (0..FIRMS).map(|row| firms.stock(row)).sum::<u64>();
    assert_eq!(carried, stocked);
    assert_eq!(left, 0);
    assert!((0..HOUSEHOLDS).all(|row| households.bread(row) <= 2));
    Ok(())
}

#[test]
fn modules_meet_at_anchor_stages_inside_each_phase() -> Result<()> {
    let anchor = || HostStage::new(StageAccess::default(), |_: &mut World| Ok(()));
    let opaque = || HostStage::new(StageAccess::everything(), |_: &mut World| Ok(()));
    let world = scheduled(|world| {
        let schedule = world.schedule();
        schedule
            .resolve_conflicts(ConflictRule::Registration)
            .phases(["morning", "evening"]);
        ["morning", "evening"].into_iter().for_each(|phase| {
            schedule.stage("clear", anchor()).during(phase);
        });
        schedule
            .stage("late", opaque())
            .during("evening")
            .after("clear");
        schedule
            .stage("work", opaque())
            .during("morning")
            .after("clear");
        schedule.stage("eat", eat).during("morning").after("clear");
        schedule
            .stage("wake", opaque())
            .during("morning")
            .before("clear");
    })?;
    assert_eq!(
        groups(&world),
        [["wake"], ["clear"], ["work"], ["eat"], ["clear"], ["late"]]
    );
    Ok(())
}

#[value(settings)]
struct Quota {
    staff: u32,
}

impl Constant for Quota {}

#[system(over = Household)]
#[access(writes(staff))]
fn assign_staff(mut row: HouseholdRow, quota: Config<Quota>) {
    row.set_staff(quota.value.staff);
}

const PROMOTED: u32 = 10;

#[system(threads)]
#[access(writes(Household::staff))]
fn promote(households: Households, members: Members) {
    if members.item < const { PROMOTED } {
        let mut row = households.claim_at(Ref::<Household>::new(members.item));
        let staff = row.staff();
        row.set_staff(staff + 100);
    }
}

#[test]
fn a_schedule_supplies_configs_and_tilings_to_its_systems_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        world
            .schedule()
            .resolve_conflicts(ConflictRule::Registration)
            .config::<Quota>(|world: &mut World| {
                Ok(QuotaLaunch {
                    staff: world.moment.day + 7,
                })
            })
            .stage("assign_staff", assign_staff)
            .stage(
                "promote",
                tiled(promote, |_world: &World| Tiling::items(PROMOTED as usize)),
            );
    })?;
    world.open()?;
    for day in 0..2 {
        world.advance()?;
        let households = world.download::<Household, HouseholdMirror>()?;
        assert!((0..HOUSEHOLDS).all(|row| {
            let promotion = u32::from(row < PROMOTED as usize) * 100;
            households.staff(row) == day + 7 + promotion
        }));
    }
    Ok(())
}

#[test]
fn the_compiler_refuses_systems_it_cannot_launch() {
    let unsupplied = refusal(scheduled(|world| {
        world.schedule().stage("assign_staff", assign_staff);
    }));
    assert_eq!(
        unsupplied,
        "assign_staff needs the config Quota, but nothing supplies it"
    );
    let untiled = refusal(scheduled(|world| {
        world.schedule().stage("promotions", promote);
    }));
    assert_eq!(
        untiled,
        "stage promotions launches promote, which runs over no table; register it with tiled()"
    );
}

#[value(settings)]
struct Roll {
    words: Words,
}

impl Resource for Roll {
    const NAME: &'static str = "roll";
}

#[system(over = Household)]
fn call_roll(id: RowId, mut roll: ResMut<Roll>) {
    let household = id.row;
    roll.value.words.set(household, household + 5);
}

#[system(over = Household)]
#[access(writes(staff))]
fn answer_roll(mut row: HouseholdRow, roll: Res<Roll>) {
    let household = row.id().row();
    row.set_staff(roll.get().words.get(household));
}

#[system(over = Household)]
#[access(writes(bread))]
fn weigh_roll(mut row: HouseholdRow, roll: Res<Roll>) {
    let household = row.id().row();
    row.set_bread(ticks(roll.get().words.get(household), 0));
}

#[test]
fn systems_that_share_a_resource_keep_their_order_and_never_fuse_with_its_writer_on_gpu()
-> Result<()> {
    let rolled = |conflicts: ConflictRule| {
        scheduled(move |world| {
            let roll = device(64).map(|device| device.empty(HOUSEHOLDS));
            world
                .schedule()
                .resolve_conflicts(conflicts)
                .resource::<Roll>(move |_: &mut World| {
                    roll.as_ref()
                        .map(|roll| RollLaunch {
                            words: roll.buffer_arg(),
                        })
                        .map_err(|error| anyhow::anyhow!("{error}"))
                })
                .stage("answer_roll", answer_roll)
                .stage("weigh_roll", weigh_roll)
                .stage("call_roll", call_roll);
        })
    };
    let groups = |world: &World| {
        world
            .schedule()
            .map(|schedule| schedule.groups())
            .unwrap_or_default()
    };
    let mut called = rolled(ConflictRule::Declared)?;
    assert_eq!(
        groups(&called),
        [vec!["call_roll"], vec!["answer_roll", "weigh_roll"]]
    );
    let registered = rolled(ConflictRule::Registration)?;
    assert_eq!(
        groups(&registered),
        [vec!["answer_roll", "weigh_roll"], vec!["call_roll"]]
    );
    called.open()?;
    let error = called.advance().map(|_| ()).unwrap_err().to_string();
    assert!(error.ends_with("holds 504500"), "{error}");
    Ok(())
}

#[table]
pub struct Deed {
    #[opening]
    holder: Unique<Household>,
    #[opening]
    issuer: Ref<Firm>,
    acres: u32,
}

#[system(over = Deed)]
#[access(reads(holder), writes(acres, Household::staff))]
fn settle_deeds(mut row: DeedRow, households: Households) {
    let holder = households.claim(row.holder());
    let mut holder = holder;
    let staff = holder.staff();
    holder.set_staff(staff + 1);
    row.set_acres(staff + 1);
}

#[system(over = Firm)]
#[access(writes(Deed::acres), index(Partition<deed::issuer>))]
fn number_deeds(row: FirmRow, deeds: Deeds, issued: Partition<deed::issuer>) {
    let firm = row.own();
    for at in 0..issued.count(firm.row()) {
        let mut deed = deeds.claim(issued.own(firm, at));
        let acres = deed.acres();
        deed.set_acres(acres + 10 * (at + 1));
    }
}

#[test]
fn unique_columns_and_owned_partitions_write_other_rows_once_on_gpu() -> Result<()> {
    const DEEDS: usize = 300;
    let mut builder = WorldBuilder::default();
    builder
        .table::<Household>()
        .table::<Firm>()
        .table::<Deed>()
        .rows::<Household>(HOUSEHOLDS)
        .rows::<Firm>(FIRMS)
        .rows::<Deed>(DEEDS);
    builder
        .schedule()
        .resolve_conflicts(ConflictRule::Registration)
        .stage("settle_deeds", settle_deeds)
        .stage("number_deeds", number_deeds);
    let mut world = builder.build(device(64)?, 1)?;
    let mut deeds = world.empty::<Deed, DeedMirror>();
    (0..DEEDS).for_each(|row| {
        deeds.set_holder(row, (row * 3) as u32);
        deeds.set_issuer(row, (row % FIRMS) as u32);
    });
    world.upload::<Deed>(&deeds.cells);
    world.open()?;
    world.advance()?;
    let households = world.download::<Household, HouseholdMirror>()?;
    let deeds = world.download::<Deed, DeedMirror>()?;
    assert!(
        (0..HOUSEHOLDS)
            .all(|row| { households.staff(row) == u32::from(row % 3 == 0 && row < 3 * DEEDS) })
    );
    assert!((0..DEEDS).all(|row| deeds.acres(row) == 1 + 10 * (row / FIRMS + 1) as u32));
    Ok(())
}

#[system(over = Firm)]
#[access(reads(output))]
fn close_deeds(row: FirmRow, mut closed: Emit<Despawn<Firm>>) {
    if row.output() == 0 {
        closed.emit(Despawn::<Firm>::new(row.id()));
    }
}

#[test]
fn removing_rows_moves_plain_and_unique_references_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .table::<Household>()
        .table::<Firm>()
        .table::<Deed>()
        .rows::<Household>(HOUSEHOLDS)
        .rows::<Firm>(FIRMS)
        .rows::<Deed>(FIRMS);
    builder.despawn::<Firm>(Pipeline::from(close_deeds));
    let mut world = builder.build(device(64)?, 1)?;
    let mut firms = world.empty::<Firm, FirmMirror>();
    (0..FIRMS).for_each(|row| firms.set_output(row, u32::from(row != 4)));
    world.upload::<Firm>(&firms.cells);
    let mut deeds = world.empty::<Deed, DeedMirror>();
    let issuer = |row: usize| if row == 4 { 0 } else { row as u32 };
    (0..FIRMS).for_each(|row| {
        deeds.set_holder(row, 7 + row as u32);
        deeds.set_issuer(row, issuer(row));
    });
    world.upload::<Deed>(&deeds.cells);
    world.open()?;
    world.advance()?;
    let deeds = world.download::<Deed, DeedMirror>()?;
    (0..FIRMS).for_each(|row| {
        let moved = issuer(row) - u32::from(issuer(row) > 4);
        assert_eq!(deeds.issuer(row), moved);
        assert_eq!(deeds.holder(row), 7 + row as u32);
    });
    Ok(())
}

#[filter(over = Firm)]
#[access(reads(stock))]
fn in_stock(row: FirmRow) -> bool {
    !lt(row.stock(), ticks(1, 0))
}

#[crate::value(exchange)]
struct StockSample {
    row: u32,
    amount: u64,
    price: f32,
    change: i32,
}

#[calculation]
fn exchanged_sum(group: &Group, id: u32) -> u32 {
    let sample = StockSample {
        row: id,
        amount: ((group.lane() + 1) as u64) << 32u64 | id as u64,
        price: group.lane() as f32,
        change: -(group.lane() as i32),
    };
    let partner = group.width() - group.lane() - 1;
    let other = sample.read_lane(group, partner);
    let same = other.row == id
        && other.price == partner as f32
        && other.change == -(partner as i32)
        && other.amount == (((partner + 1) as u64) << 32u64 | id as u64);
    group.sum(select(same, group.lane() + 1, 0))
}

#[crate::model(collective)]
fn check_exchange(row: &mut Firm, group: Group) {
    let sum = exchanged_sum(&group, row.id().row());
    let loss = select(group.lane() % 4 == 2, 0.5f32, 1.0f32);
    let first = group.min_loss(loss, group.lane());
    if group.leader() {
        row.output = sum;
        row.price = first;
    }
}

#[test]
fn records_cross_planes_and_equal_losses_choose_the_first_rank_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(17);
    let world = builder.build(device(64)?, 1)?;
    world.play().run(check_exchange);
    world.check()?;
    let firms = world.read::<Firm>()?;
    for row in 0..17 {
        assert_eq!(firms.output(row), 64 * 65 / 2);
        assert_eq!(firms.price(row), 2);
    }
    Ok(())
}

struct Tier;

impl Key for Tier {
    const COUNT: KeyCount = KeyCount::Fixed(3);
}

#[calculation]
fn weighted_total(tiers: &Ranks<Tier>, amount: u32) -> u32 {
    let weight = tiers.position() + 1;
    let total = tiers.sum(weight);
    let share = tiers.allocate(amount, weight, total);
    tiers.sum(share * weight)
}

#[crate::model]
#[filter(in_stock)]
fn apportion(row: &mut Firm, tiers: Ranks<Tier>) {
    let total = weighted_total(&tiers, row.price);
    query(|| {
        once(|| {
            row.output = total;
        });
    });
}

#[system(over = Firm, lanes = Workgroup)]
fn apportion_wide(mut row: FirmRow, tiers: Ranks<Tier>, group: Group) {
    let total = weighted_total(&tiers, row.price());
    if group.leader() {
        row.set_price(total);
    }
}

#[test]
fn ranked_keys_split_the_same_amount_in_tiles_and_wider_groups_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(73);
    let mut world = builder.build(device(64)?, 1)?;
    world.fill::<Firm>(|firms, row| {
        firms.set_price(row, row as u32);
        firms.set_stock(row, (row % 2) as u64);
    });
    let spec = world.instance(apportion).spec;
    assert_eq!(
        spec.lanes,
        crate::system::Lanes::Tile(crate::system::Tile::Quad)
    );
    assert!(spec.filter.is_some());
    world.play().run(apportion).run(apportion_wide);
    world.check()?;
    let firms = world.read::<Firm>()?;
    for row in 0..73 {
        let amount = row as u32;
        let expected = 3 * amount - amount / 6 - amount / 2;
        assert_eq!(firms.price(row), expected);
        assert_eq!(firms.output(row), expected * (amount % 2));
    }
    Ok(())
}

#[crate::model]
#[tile(crate::system::Tile::Eight)]
#[filter(in_stock)]
fn count_stocked_lanes(row: &mut Firm, group: Group) {
    let lanes = exchanged_sum(&group, row.id().row());
    if group.leader() {
        row.output = row.output + lanes;
        row.stock = zero();
    }
}

#[test]
fn filtered_tiles_cover_each_active_row_once_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(HOUSEHOLDS + 3);
    let mut world = builder.build(device(64)?, 1)?;
    assert!(world.instance(count_stocked_lanes).spec.filter.is_some());
    let tile = crate::system::Tile::Eight;
    let width = match world.lane_mode(crate::system::Lanes::Tile(tile)) {
        crate::system::LaneMode::Tile(tile) => tile.width(),
        _ => bad_econ_compute::capabilities::SIMDGROUP_WIDTH,
    };
    for stride in [1, 3, 127, HOUSEHOLDS + 4] {
        world.fill::<Firm>(|firms, row| {
            firms.set_stock(row, u64::from((row + 1).is_multiple_of(stride)));
        });
        world.play().run(count_stocked_lanes);
        world.play().run(count_stocked_lanes);
        world.check()?;
        let firms = world.read::<Firm>()?;
        for row in 0..HOUSEHOLDS + 3 {
            let active = u32::from((row + 1).is_multiple_of(stride));
            assert_eq!(
                firms.output(row),
                active * width * (width + 1) / 2,
                "row {row}, stride {stride}"
            );
        }
    }
    Ok(())
}

#[system(over = Firm, filter = in_stock)]
#[access(writes(output))]
fn count_stocked(mut row: FirmRow) {
    let output = row.output();
    row.set_output(output + 1);
}

#[system(over = Firm)]
#[access(reads(price), writes(stock))]
fn sell_out(mut row: FirmRow) {
    if row.price() == 3 {
        row.set_stock(zero());
    }
}

#[system(over = Firm, filter = in_stock)]
#[access(writes(price))]
fn reprice_stocked(mut row: FirmRow) {
    row.set_price(50);
}

#[test]
fn filtered_systems_visit_only_admitted_rows_and_follow_their_columns_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(HOUSEHOLDS);
    builder
        .schedule()
        .resolve_conflicts(ConflictRule::Registration)
        .stage("count_stocked", count_stocked)
        .stage("sell_out", sell_out)
        .stage("reprice_stocked", reprice_stocked);
    let mut world = builder.build(device(64)?, 1)?;
    let groups = world.schedule().map(|schedule| schedule.groups());
    assert_eq!(
        groups.unwrap_or_default(),
        [["count_stocked"], ["sell_out"], ["reprice_stocked"]]
    );
    let stock = |row: usize| u64::from(row.is_multiple_of(3));
    let price = |row: usize| 3 + row as u32 % 2;
    let mut firms = world.empty::<Firm, FirmMirror>();
    (0..HOUSEHOLDS).for_each(|row| {
        firms.set_stock(row, stock(row));
        firms.set_price(row, price(row));
    });
    world.upload::<Firm>(&firms.cells);
    world.open()?;
    [
        world.instance(count_stocked),
        world.instance(sell_out),
        world.instance(reprice_stocked),
    ]
    .into_iter()
    .for_each(|instance| world.launch(&[instance]));
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..HOUSEHOLDS).for_each(|row| {
        assert_eq!(firms.output(row), u32::from(stock(row) > 0), "firm {row}");
        let kept = stock(row) > 0 && price(row) != 3;
        assert_eq!(firms.price(row), if kept { 50 } else { price(row) });
    });
    Ok(())
}

#[calculation]
fn stock_value(row: &FirmRow) -> u32 {
    let mut total = row.output();
    for _ in 0..32u32 {
        total += row.price();
    }
    total
}

#[system(over = Firm)]
fn quote_stock(mut row: FirmRow, draw: Draw<Wander>, quota: Config<Quota>) {
    if row.price() > 0 && !lt(row.stock(), ticks(1, 0)) {
        let total = stock_value(&row) + quota.value.staff;
        let same = draw.word(0) == draw.for_subject(row.id().row(), 0);
        row.set_output(select(same, total, 0));
    }
}

#[system(over = Firm)]
fn revise_quote(mut row: FirmRow, draw: Draw<Wander>) {
    let old: u32 = row.price();
    let units: Ticks = row.stock();
    row.set_price(old + 1);
    if old == 2 {
        let same = draw.word(1) == draw.for_subject(row.id().row(), 1);
        let value = stock_value(&row) + old + native(units) as u32;
        row.set_output(select(same, value, 0));
    }
}

#[test]
fn split_systems_prepare_every_row_once_and_carry_only_current_values_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.populate::<Firm>(HOUSEHOLDS, |firms, row| {
        firms.set_price(row, u32::from(row.is_multiple_of(5)));
        firms.set_stock(row, 1 + row as u64);
    });
    builder.schedule().stage(
        "partial",
        tiled(revise_quote, |_world: &World| Tiling::over(64, 64)),
    );
    let mut world = builder.open(7)?;
    assert!(world.instance(revise_quote).spec.filter.is_some());
    for step in 1..=4 {
        world.play().run(revise_quote);
        world.check()?;
        let firms = world.read::<Firm>()?;
        for row in 0..HOUSEHOLDS {
            let price = step + u32::from(row.is_multiple_of(5));
            let expected = u32::from(price > 2) * (3 * 32 + 3 + row as u32);
            assert_eq!(firms.price(row), price);
            assert_eq!(firms.output(row), expected);
        }
    }
    world.advance()?;
    let firms = world.read::<Firm>()?;
    for row in 0..HOUSEHOLDS {
        let expected = 4 + u32::from(row.is_multiple_of(5)) + u32::from(row < 64);
        assert_eq!(firms.price(row), expected);
    }
    Ok(())
}

#[system(over = Firm)]
fn mark_stock(mut row: FirmRow) {
    if row.price() > 0 && !lt(row.stock(), ticks(1, 0)) {
        row.set_output(1);
    }
}

#[test]
fn guarded_systems_pack_rows_and_keep_their_draws_across_changes_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(HOUSEHOLDS);
    builder.config::<Quota>(|| QuotaLaunch { staff: 2 });
    builder
        .schedule()
        .stage("mark", mark_stock)
        .stage("quote", quote_stock)
        .after("mark");
    let mut world = builder.build(device(64)?, 1)?;
    assert!(quote_stock.spec().filter.is_none());
    assert_eq!(groups(&world), [["mark"], ["quote"]]);
    let mut firms = world.empty::<Firm, FirmMirror>();
    for row in 0..HOUSEHOLDS {
        firms.set_stock(row, u64::from(row.is_multiple_of(3)));
        firms.set_price(row, 3 + row as u32 % 2);
    }
    world.upload::<Firm>(&firms.cells);
    world.open()?;
    assert!(world.instance(quote_stock).spec.filter.is_some());
    assert!(world.instance(mark_stock).spec.filter.is_none());
    world.advance()?;
    world.launch(&[world.instance(sell_out)]);
    world.launch(&[world.instance(quote_stock)]);
    world.check()?;
    let firms = world.read::<Firm>()?;
    for row in 0..HOUSEHOLDS {
        let expected = match row % 6 {
            0 => 1 + 32 * 3 + 2,
            3 => 1 + 2 * (32 * 4 + 2),
            _ => 0,
        };
        assert_eq!(firms.output(row), expected, "firm {row}");
    }
    Ok(())
}

#[system(over = Firm)]
fn price_by_lane(mut row: FirmRow, members: Members) {
    if row.price() > 0 {
        let value = stock_value(&row) + members.unit;
        row.set_price(value);
    }
}

#[system(over = Firm)]
fn price_by_position(mut row: FirmRow) {
    if row.price() > 0 && physical_lane() == 7 {
        let value = stock_value(&row);
        row.set_price(value);
    }
}

#[system(over = Firm)]
fn withdraw_stock(mut row: FirmRow) {
    if row.price() > 0 {
        let value = stock_value(&row);
        row.set_output(value + 1);
        row.set_price(0);
    }
}

#[test]
fn lane_dependent_rows_stay_in_place_and_consumed_guards_empty_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(HOUSEHOLDS);
    let mut world = builder.build(device(64)?, 1)?;
    let mut firms = world.empty::<Firm, FirmMirror>();
    firms.set_price(7, 3);
    world.upload::<Firm>(&firms.cells);
    world.open()?;
    assert!(world.instance(price_by_lane).spec.filter.is_none());
    assert!(world.instance(price_by_position).spec.filter.is_none());
    assert!(world.instance(withdraw_stock).spec.filter.is_some());
    world.launch(&[world.instance(price_by_lane)]);
    world.launch(&[world.instance(price_by_position)]);
    world.launch(&[world.instance(withdraw_stock)]);
    world.launch(&[world.instance(withdraw_stock)]);
    world.check()?;
    let firms = world.read::<Firm>()?;
    for row in 0..HOUSEHOLDS {
        assert_eq!(firms.price(row), 0);
        assert_eq!(
            firms.output(row),
            u32::from(row == 7) * (32 * 32 * (32 * 3 + 7) + 1)
        );
    }
    Ok(())
}

pub struct Shift;

impl crate::table::Key for Shift {
    const COUNT: crate::table::KeyCount = crate::table::KeyCount::Fixed(3);
}

#[system(over = Household, per = Shift)]
#[access(writes(staff))]
fn overstaff(mut row: HouseholdRow) {
    row.set_staff(1);
}

#[test]
fn a_system_that_runs_per_key_cannot_write_a_cell_its_keys_share_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        world.schedule().stage("overstaff", overstaff);
    })?;
    world.open()?;
    let error = world.advance().map(|_| ()).unwrap_err();
    assert!(
        format!("{error:#}").contains("Household::staff has one cell per row"),
        "{error:#}"
    );
    Ok(())
}

#[record]
pub struct Countdown {
    household: Unique<Household>,
    left: u32,
}

#[system(over = Household)]
fn start_countdown(row: HouseholdRow, mut started: Emit<Countdown>) {
    let left = row.id().row() % 10;
    if left > 0 {
        started.emit(Countdown {
            household: row.own(),
            left,
        });
    }
}

#[system(over = Stream<Countdown>)]
#[access(writes(Household::staff))]
fn tick_down(now: Countdown, households: Households, mut next: Emit<Countdown>) {
    let mut household = households.claim(now.household);
    let staff = household.staff();
    household.set_staff(staff + 1);
    if now.left > 1 {
        next.emit(Countdown {
            household: now.household,
            left: now.left - 1,
        });
    }
}

#[test]
fn a_loop_over_an_empty_stream_stops_long_before_its_limit_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        world.schedule().stage(
            "countdown",
            Pipeline::<Countdown>::from(start_countdown)
                .repeat_until_empty(1_000_000, |round| round.then(tick_down)),
        );
    })?;
    world.open()?;
    world.advance()?;
    let households = world.download::<Household, HouseholdMirror>()?;
    assert!((0..HOUSEHOLDS).all(|row| households.staff(row) == row as u32 % 10));
    Ok(())
}

const STREETS: u32 = 4;

#[record]
pub struct Appetite {
    street: u32,
    wanted: Ticks,
    buyer: Ref<Household>,
}

#[record]
pub struct Shelf {
    street: u32,
    stock: Ticks,
    seller: Ref<Firm>,
}

#[record]
pub struct Delivery {
    buyer: Ref<Household>,
    seller: Ref<Firm>,
    amount: Ticks,
}

#[system(over = Household)]
fn grow_hungry(row: HouseholdRow, mut hungry: Emit<Appetite>) {
    let household = row.id().row();
    hungry.emit(Appetite {
        street: household % const { STREETS },
        wanted: ticks(1 + household % 3, 0),
        buyer: row.id(),
    });
}

#[system(over = Firm)]
#[access(reads(stock))]
fn stock_shelves(row: FirmRow, mut shelves: Emit<Shelf>) {
    shelves.emit(Shelf {
        street: row.id().row() % const { STREETS },
        stock: row.stock(),
        seller: row.id(),
    });
}

#[system(over = Stream<Trade>)]
fn name_parties(
    trade: Trade,
    hungry: Records<Appetite>,
    shelves: Records<Shelf>,
    mut deliveries: Emit<Delivery>,
) {
    deliveries.emit(Delivery {
        buyer: hungry.at(trade.claim).buyer,
        seller: shelves.at(trade.offer).seller,
        amount: trade.amount,
    });
}

#[test]
fn joined_streams_clear_inside_a_pipeline_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        let streets = KeyWidth::Bits(2);
        world.schedule().stage(
            "bread_market",
            Pipeline::<Appetite>::from(grow_hungry)
                .sort_by::<appetite::street>(streets)
                .join(Pipeline::<Shelf>::from(stock_shelves).sort_by::<shelf::street>(streets))
                .through(Clearing {
                    claims: Side {
                        group: FieldSpan::of::<appetite::street>(),
                        quantity: FieldSpan::of::<appetite::wanted>(),
                    },
                    offers: Side {
                        group: FieldSpan::of::<shelf::street>(),
                        quantity: FieldSpan::of::<shelf::stock>(),
                    },
                    terms: Terms::Any,
                })
                .then::<_, Delivery>(name_parties)
                .scatter::<delivery::buyer, delivery::amount, household::bread>(Posting::Credit)
                .scatter::<delivery::seller, delivery::amount, firm::stock>(Posting::Debit),
        );
    })?;
    let stock = |firm: usize| [10, 2000, 37, 0][firm % STREETS as usize];
    let mut firms = world.empty::<Firm, FirmMirror>();
    (0..FIRMS).for_each(|row| firms.set_stock(row, stock(row)));
    world.upload::<Firm>(&firms.cells);
    world.open()?;
    world.advance()?;
    let households = world.download::<Household, HouseholdMirror>()?;
    let firms = world.download::<Firm, FirmMirror>()?;
    let on = |rows: usize, street: usize| (street..rows).step_by(STREETS as usize);
    (0..STREETS as usize).for_each(|street| {
        let wanted = on(HOUSEHOLDS, street)
            .map(|row| 1 + row as u64 % 3)
            .sum::<u64>();
        let supplied = on(FIRMS, street).map(stock).sum::<u64>();
        let eaten = on(HOUSEHOLDS, street)
            .map(|row| households.bread(row))
            .sum::<u64>();
        let left = on(FIRMS, street).map(|row| firms.stock(row)).sum::<u64>();
        assert_eq!(eaten, wanted.min(supplied), "street {street}");
        assert_eq!(left, supplied - eaten, "street {street}");
    });
    Ok(())
}

#[table(spare_percent = 100)]
pub struct Citizen {
    #[identity]
    number: Ticks,
    #[opening]
    age: u32,
    parent: Option<Ref<Citizen>>,
}

#[table]
pub struct Letter {
    #[opening]
    recipient: Ticks,
    delivered: Option<Ref<Citizen>>,
}

#[record]
pub struct Cradle {
    parent: Ref<Citizen>,
}

#[system(over = Citizen)]
#[access(writes(age))]
fn grow_older(mut row: CitizenRow) {
    let age = row.age();
    row.set_age(age + 1);
}

#[system(over = Citizen)]
#[access(reads(age))]
fn give_birth(row: CitizenRow, mut cradles: Emit<Cradle>) {
    if row.age() == 20 {
        cradles.emit(Cradle { parent: row.id() });
    }
}

#[system(over = Citizen)]
#[access(reads(age))]
fn pass_away(row: CitizenRow, mut gone: Emit<Despawn<Citizen>>) {
    if row.age() >= 80 {
        gone.emit(Despawn::<Citizen>::new(row.id()));
    }
}

#[system(over = Stream<Cradle>)]
#[access(writes(Citizen::parent))]
fn name_parent(cradle: Cradle, mut child: CitizenRow) {
    child.set_parent(Link::<Citizen>::some(cradle.parent));
}

#[system(over = Letter)]
#[access(reads(recipient, Citizen::number), writes(delivered))]
fn deliver_letters(mut row: LetterRow, citizens: Citizens) {
    row.set_delivered(citizens.find(row.recipient()));
}

const CITIZENS: usize = 100;

fn town() -> Result<World> {
    let mut builder = WorldBuilder::default();
    builder
        .table::<Citizen>()
        .table::<Letter>()
        .rows::<Citizen>(CITIZENS)
        .rows::<Letter>(CITIZENS * 2);
    builder
        .schedule()
        .resolve_conflicts(ConflictRule::Registration)
        .stage("deliver_letters", deliver_letters)
        .stage("grow_older", grow_older);
    builder.despawn::<Citizen>(Pipeline::from(pass_away));
    builder.spawn::<Citizen, Cradle, _>(Pipeline::from(give_birth), name_parent);
    let mut world = builder.build(device(64)?, 3)?;
    let mut citizens = world.empty::<Citizen, CitizenMirror>();
    (0..CITIZENS).for_each(|row| citizens.set_age(row, row as u32));
    world.upload::<Citizen>(&citizens.cells);
    let mut letters = world.empty::<Letter, LetterMirror>();
    (0..CITIZENS * 2).for_each(|row| letters.set_recipient(row, row as u64));
    world.upload::<Letter>(&letters.cells);
    world.open()?;
    Ok(world)
}

#[test]
fn identities_survive_births_and_deaths_and_resolve_to_rows_on_gpu() -> Result<()> {
    let mut world = town()?;
    let capacity = world.table("Citizen").stride;
    (0..3).try_for_each(|_| world.advance().map(|_| ()))?;
    let citizens = world.download::<Citizen, CitizenMirror>()?;
    let rows = world.table("Citizen").rows;
    let expected = (1..=77).chain([101, 102, 103]).collect::<Vec<u64>>();
    let ids = (0..rows)
        .map(|row| citizens.number(row))
        .collect::<Vec<_>>();
    assert_eq!(ids, expected);
    (0..3).for_each(|born| {
        let row = rows - 3 + born;
        assert_eq!(citizens.parent(row), Some(19 - born as u32));
        assert_eq!(
            world.find::<Citizen>(citizens.number(row)).ok(),
            Some(Some(row))
        );
    });
    assert_eq!(world.find::<Citizen>(100)?, None);
    assert!(world.table("Citizen").stride <= capacity);
    world.advance()?;
    let letters = world.download::<Letter, LetterMirror>()?;
    let moved = world.download::<Citizen, CitizenMirror>()?;
    (0..CITIZENS * 2).for_each(|row| {
        let recipient = letters.recipient(row);
        let held = letters.delivered(row).map(|at| moved.number(at as usize));
        let living =
            ids.contains(&recipient) && world.find::<Citizen>(recipient).ok().flatten().is_some();
        assert_eq!(held, living.then_some(recipient), "letter {row}");
    });
    Ok(())
}

#[test]
fn a_birth_fills_spare_rows_without_moving_the_table_on_gpu() -> Result<()> {
    use bad_econ_compute::gpu::tensor::same_buffer;
    let mut world = town()?;
    let mut citizens = world.download::<Citizen, CitizenMirror>()?;
    (0..CITIZENS).for_each(|row| citizens.set_age(row, if row == 7 { 19 } else { 30 }));
    world.upload::<Citizen>(&citizens.cells);
    world.open()?;
    let before = world.table("Citizen").buffer.clone();
    world.advance()?;
    assert!(same_buffer(&before, &world.table("Citizen").buffer));
    assert_eq!(world.table("Citizen").rows, CITIZENS + 1);
    let citizens = world.download::<Citizen, CitizenMirror>()?;
    assert_eq!(citizens.parent(CITIZENS), Some(7));
    assert_eq!(citizens.age(CITIZENS), 0);
    assert_eq!(citizens.number(CITIZENS), CITIZENS as u64 + 1);
    let digest = world.digest()?;
    let checkpoint = world.checkpoint()?;
    world.advance()?;
    let mut resumed = town()?;
    resumed.restore(&checkpoint)?;
    assert_eq!(resumed.digest()?, digest);
    resumed.advance()?;
    assert_eq!(resumed.digest()?, world.digest()?);
    Ok(())
}

struct Diners;
struct Bills;
struct Takings;
struct Served;

#[record]
pub struct Seat {
    firm: Ref<Firm>,
    bill: u32,
}

impl List for Diners {
    type Row = Seat;
}

impl Tally for Takings {
    type By = Firm;
}

impl Tally for Served {
    type By = Firm;
}

impl Tally for Bills {
    type By = Firm;
}

#[parameters]
struct Menu {
    dish: u32,
}

#[system(over = Household)]
fn sit_down(id: RowId, menu: Menu, mut diners: Listing<Diners>, mut bills: Post<Bills>) {
    let firm = id.row % const { FIRMS as u32 };
    if id.row.is_multiple_of(2) {
        diners.list(Seat {
            firm: Ref::<Firm>::new(firm),
            bill: menu.dish + id.row,
        });
    }
    bills.post_amount(firm, ticks(u32::MAX - id.row, 3));
}

#[system(over = Household)]
#[access(writes(staff))]
fn eat_out(
    mut household: HouseholdRow,
    diners: Listed<Diners>,
    mut takings: Post<Takings>,
    mut served: Post<Served>,
) {
    let row = household.id().row();
    let neighbour = row ^ 1;
    let seated = diners.holds(neighbour);
    let mut bill = 0u32;
    let mut firm = 0u32;
    if seated {
        let seat = diners.at(neighbour);
        bill = seat.bill;
        firm = seat.firm.row();
    }
    household.set_staff(bill);
    takings.post(firm, bill, 0u32);
    served.post(firm, 0u32, seated as u32);
}

#[system(over = Firm)]
#[access(writes(price, output, stock))]
fn cash_up(mut firm: FirmRow, takings: Sums<Takings>, served: Sums<Served>, bills: Sums<Bills>) {
    let row = firm.id().row();
    firm.set_price(takings.first(row));
    firm.set_output(served.second(row));
    firm.set_stock(bills.amount(row));
}

struct Guests;

impl Tally for Guests {
    type By = Firm;
}

#[system(over = Listed<Diners>)]
fn greet(id: RowId, diners: Listed<Diners>, households: Households, mut guests: Post<Guests>) {
    if diners.holds(id.row) {
        let seat = diners.at(id.row);
        let staff = households.at(Ref::<Household>::new(id.row ^ 1)).staff();
        guests.post(seat.firm.row(), staff, seat.bill);
    }
}

#[system(over = Firm)]
fn settle_up(mut firm: FirmRow, guests: Sums<Guests>) {
    let row = firm.id().row();
    firm.set_price(guests.first(row));
    firm.set_output(guests.second(row));
}

#[test]
fn a_system_runs_over_the_rows_of_a_list_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let play = Play::new(&world).tune(Menu { dish: 7 });
    play.run(sit_down).run(eat_out).run(greet).run(settle_up);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| {
        let billed = (0..HOUSEHOLDS)
            .filter(|row| row.is_multiple_of(2) && row % FIRMS == firm)
            .map(|row| 7 + row)
            .sum::<usize>();
        assert_eq!(firms.price(firm) as usize, billed);
        assert_eq!(firms.output(firm) as usize, billed);
    });
    play.hand_over::<Diners>(StreamStore::vacant::<Seat>(&world.device))
        .run(greet)
        .run(settle_up);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| assert_eq!(firms.price(firm), 0));
    Ok(())
}

#[test]
fn a_scheduled_series_passes_lists_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        world.parameters(Menu { dish: 7 }).schedule().stage(
            "supper",
            Series::of(sit_down)
                .then(eat_out)
                .then(greet)
                .then(settle_up),
        );
    })?;
    world.open()?;
    (0..2).try_for_each(|_| world.advance().map(|_| ()))?;
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| {
        let billed = (0..HOUSEHOLDS)
            .filter(|row| row.is_multiple_of(2) && row % FIRMS == firm)
            .map(|row| 7 + row)
            .sum::<usize>();
        assert_eq!(firms.price(firm) as usize, billed);
        assert_eq!(firms.output(firm) as usize, billed);
    });
    Ok(())
}

#[test]
fn a_play_passes_lists_and_totals_between_its_systems_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let play = Play::new(&world).tune(Menu { dish: 100 });
    play.run(sit_down).run(eat_out).run(cash_up);
    let diners = play.list::<Diners>();
    play.hand_over::<Diners>(StreamStore::vacant::<Seat>(&world.device))
        .hand_over::<Diners>(diners);
    let households = world.download::<Household, HouseholdMirror>()?;
    let firms = world.download::<Firm, FirmMirror>()?;
    let seated = |row: usize| (row ^ 1).is_multiple_of(2) && (row ^ 1) < HOUSEHOLDS;
    let bill = |row: usize| match seated(row) {
        true => 100 + (row ^ 1),
        false => 0,
    };
    (0..HOUSEHOLDS).for_each(|row| assert_eq!(households.staff(row) as usize, bill(row)));
    (0..FIRMS).for_each(|firm| {
        let guests =
            || (0..HOUSEHOLDS).filter(move |&row| seated(row) && (row ^ 1) % FIRMS == firm);
        let owed = (0..HOUSEHOLDS)
            .filter(|row| row % FIRMS == firm)
            .map(|row| (3u64 << 32) + u64::from(u32::MAX) - row as u64)
            .sum::<u64>();
        assert_eq!(
            firms.price(firm) as usize,
            guests().map(bill).sum::<usize>()
        );
        assert_eq!(firms.output(firm) as usize, guests().count());
        assert_eq!(firms.stock(firm), owed);
    });
    Ok(())
}

#[system(over = Firm)]
fn post_tips(id: RowId, mut bills: Post<Bills>) {
    bills.post_amount(0u32, ticks(0x0001_ffff, 0));
    bills.post_amount(1u32, ticks(u32::MAX, 0));
    if id.row == 0 {
        bills.post_amount(2u32, ticks(u32::MAX, u32::MAX - 1));
        bills.post_amount(3u32, ticks(u32::MAX, u32::MAX));
    }
    if id.row == 1 {
        bills.post_amount(2u32, ticks(1, 0));
    }
}

#[system(over = Firm)]
#[access(writes(stock))]
fn bank_tips(mut firm: FirmRow, bills: Sums<Bills>) {
    firm.set_stock(bills.amount(firm.id().row()));
}

#[test]
fn any_number_of_rows_can_post_amounts_to_one_row_on_gpu() -> Result<()> {
    let rows = 200_001;
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(rows);
    let mut world = builder.build(device(64)?, 1)?;
    world.open()?;
    Play::new(&world).run(post_tips).run(bank_tips);
    let firms = world.download::<Firm, FirmMirror>()?;
    assert_eq!(firms.stock(0), rows as u64 * 0x0001_ffff);
    assert_eq!(firms.stock(1), rows as u64 * u64::from(u32::MAX));
    assert_eq!(firms.stock(2), u64::from(u32::MAX) << u32::BITS);
    assert_eq!(firms.stock(3), u64::MAX);
    assert_eq!(firms.stock(4), 0);
    Ok(())
}

#[system(over = Firm)]
fn reserve_pay(mut firm: FirmRow) {
    let minutes = firm.price();
    let entire = ticks(u32::MAX, u32::MAX);
    let grant = reserve_shifts(entire, entire, u32::MAX, minutes, u32::MAX);
    let last = advance(grant.cash_left, entire, entire);
    firm.set_cash(last.share);
    firm.set_stock(grant.slots_left);
}

#[test]
fn shift_capacity_and_advance_round_at_full_width_on_gpu() -> Result<()> {
    let minutes = |row: usize| match row {
        257 => u32::MAX,
        _ => row as u32,
    };
    let mut builder = WorldBuilder::default();
    builder.populate::<Firm>(258, move |firms, row| firms.set_price(row, minutes(row)));
    let mut world = builder.build(device(64)?, 1)?;
    world.open()?;
    world.play().run(reserve_pay);
    let firms = world.read::<Firm>()?;
    let wage = u64::from(u32::MAX);
    for row in 0..258 {
        let price = u64::from(minutes(row)) * wage;
        let shifts = wage.min(u64::MAX.checked_div(price).unwrap_or(wage));
        assert_eq!(firms.cash(row), shifts * price);
        assert_eq!(firms.stock(row), u64::MAX - shifts);
    }
    Ok(())
}

const RECIPIENTS: u32 = 251;

#[system(over = Firm)]
fn split_budget(mut firm: FirmRow) {
    let row = firm.id().row();
    let budget = ticks(u32::MAX, u32::MAX);
    let entire = ticks(const { RECIPIENTS }, 0);
    let allocation = allocate(ticks(row, 0), ticks(row + 1, 0), budget, entire);
    let claim = select(row.is_multiple_of(2), allocation.share, budget);
    let payment = cover(allocation.share, claim);
    firm.set_cash(allocation.share);
    firm.set_stock(payment.paid);
}

#[test]
fn rounded_shares_pay_only_fully_funded_claims_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder.table::<Firm>().rows::<Firm>(RECIPIENTS as usize);
    let mut world = builder.build(device(64)?, 1)?;
    world.open()?;
    world.play().run(split_budget);
    let firms = world.download::<Firm, FirmMirror>()?;
    let prefix = |at: u32| u128::from(at) * u128::from(u64::MAX) / u128::from(RECIPIENTS);
    for row in 0..RECIPIENTS {
        let expected = (prefix(row + 1) - prefix(row)) as u64;
        assert_eq!(firms.cash(row as usize), expected);
        assert_eq!(
            firms.stock(row as usize),
            u64::from(row.is_multiple_of(2)) * expected
        );
    }
    Ok(())
}

struct Census;

impl Sheet for Census {
    const COLUMNS: usize = 2;
}

#[system(over = Household)]
#[access(reads(cash))]
fn take_census(household: HouseholdRow, mut census: Fill<Census>) {
    census.fill(0u32, ticks(1, 0));
    census.fill(1u32, household.cash());
}

#[test]
fn the_host_reads_the_totals_of_a_sheet_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let households = world.download::<Household, HouseholdMirror>()?;
    let cash = (0..HOUSEHOLDS).map(|row| households.cash(row)).sum::<u64>();
    let counted = |world: &World| {
        let counted = Play::new(world).run(take_census).sheet::<Census>();
        world.device.read(&counted).map(|words| decode(&words))
    };
    assert_eq!(counted(&world)?, [HOUSEHOLDS as u64, cash]);
    let vacant = world.table("Household").with_rows(0);
    world.adopt([vacant]);
    assert_eq!(counted(&world)?, [0, 0]);
    Ok(())
}

#[table]
pub struct Stretch {
    low: u32,
    high: u32,
}

#[system(over = Stretch)]
fn pull_stretch(mut stretch: StretchRow, menu: Menu, mut faults: Faults) {
    let high = stretch.low() + stretch.high() + menu.dish;
    stretch.set_high(high);
    faults.raise(const { FaultId::of::<ArithmeticOverflow>() }, high > 1000);
}

#[test]
fn a_small_world_holds_tables_laid_over_buffers_on_gpu() -> Result<()> {
    let device = device(64)?;
    let stretched = |dish: u32, rows: usize| -> Result<(Vec<u32>, Result<()>)> {
        let buffer = device.tensor(&[1, 2, 3, 10, 20, 30]);
        let world = World::holding(&device, [TableStore::laid_over::<Stretch>(&buffer, rows)]);
        Play::new(&world).tune(Menu { dish }).run(pull_stretch);
        Ok((device.read(&buffer)?, world.check()))
    };
    let (words, checked) = stretched(100, 3)?;
    assert_eq!(words, [1, 2, 3, 111, 122, 133]);
    assert!(checked.is_ok());
    assert!(stretched(980, 3)?.1.is_err());
    let (words, checked) = stretched(980, 0)?;
    assert_eq!(words, [1, 2, 3, 10, 20, 30]);
    assert!(checked.is_ok());
    Ok(())
}

struct Rounds;

impl List for Rounds {
    type Row = Seat;
}

#[system(over = Household)]
fn order_rounds(id: RowId, menu: Menu, mut rounds: ListMany<Rounds>) {
    for round in 0..id.row % menu.dish {
        rounds.list(Seat {
            firm: Ref::<Firm>::new(id.row % const { FIRMS as u32 }),
            bill: round + 1,
        });
    }
}

#[system(over = Listed<Rounds>)]
fn pour(id: RowId, rounds: Listed<Rounds>, mut guests: Post<Guests>) {
    let seat = rounds.at(id.row);
    guests.post(seat.firm.row(), seat.bill, 1u32);
}

#[test]
fn a_row_lists_any_number_of_records_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let rounds = |row: usize| row % 7;
    let play = Play::new(&world).tune(Menu { dish: 7 });
    let listed = play.list_many::<Rounds>(order_rounds)?;
    assert_eq!(listed.capacity, (0..HOUSEHOLDS).map(rounds).sum::<usize>());
    play.run(pour).run(settle_up);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| {
        let poured = (firm..HOUSEHOLDS).step_by(FIRMS).map(rounds);
        assert_eq!(
            firms.price(firm) as usize,
            poured
                .clone()
                .map(|rounds| rounds * (rounds + 1) / 2)
                .sum::<usize>()
        );
        assert_eq!(firms.output(firm) as usize, poured.sum::<usize>());
    });
    let dry = Play::new(&world).tune(Menu { dish: 1 });
    assert_eq!(dry.list_many::<Rounds>(order_rounds)?.capacity, 0);
    dry.run(pour).run(settle_up);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| assert_eq!(firms.output(firm), 0));
    Ok(())
}

#[system(over = Firm)]
fn read_the_board(mut firm: FirmRow, diners: Packed<Diners>) {
    let row = firm.id().row();
    firm.set_price(diners.count());
    firm.set_output(diners.at(row % max(diners.count(), 1)).bill);
}

#[test]
fn a_packed_list_holds_its_rows_in_order_and_knows_their_number_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let play = Play::new(&world).tune(Menu { dish: 100 });
    play.run(sit_down).pack::<Diners>().run(read_the_board);
    let firms = world.download::<Firm, FirmMirror>()?;
    let seated = HOUSEHOLDS.div_ceil(2);
    (0..FIRMS).for_each(|firm| {
        assert_eq!(firms.price(firm) as usize, seated);
        assert_eq!(firms.output(firm) as usize, 100 + 2 * (firm % seated));
    });
    play.hand_over::<Diners>(StreamStore::vacant::<Seat>(&world.device))
        .pack::<Diners>()
        .run(read_the_board);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| assert_eq!(firms.price(firm), 0));
    Ok(())
}

#[parameters]
struct Opening {
    first: u32,
}

#[system(over = Firm)]
fn serve_the_queue(mut firm: FirmRow, opening: Opening, diners: Packed<Diners>) {
    let queue = diners.queue::<seat::firm, seat::bill>(firm.id().row(), opening.first);
    let mut served = 0u32;
    for turn in 0..queue.length() {
        served = served * 31 + diners.at(queue.place(turn)).bill;
    }
    firm.set_price(served);
    firm.set_output(queue.length());
}

#[test]
fn a_lined_up_list_is_served_in_turn_from_any_seat_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    [0, 100, 477, 100 + HOUSEHOLDS as u32]
        .into_iter()
        .try_for_each(|first| {
            let play = Play::new(&world)
                .tune(Menu { dish: 100 })
                .tune(Opening { first });
            play.run(sit_down)
                .line_up::<Diners, seat::firm>()
                .run(serve_the_queue);
            let firms = world.download::<Firm, FirmMirror>()?;
            (0..FIRMS).for_each(|firm| {
                let seated = (0..HOUSEHOLDS)
                    .filter(|row| row.is_multiple_of(2) && row % FIRMS == firm)
                    .map(|row| 100 + row as u32);
                let (waiting, ahead) = seated.partition::<Vec<_>, _>(|&bill| bill < first);
                let served = ahead.iter().chain(&waiting).fold(0u32, |served, bill| {
                    served.wrapping_mul(31).wrapping_add(*bill)
                });
                assert_eq!(firms.price(firm), served, "firm {firm} from {first}");
                assert_eq!(firms.output(firm) as usize, ahead.len() + waiting.len());
            });
            play.hand_over::<Diners>(StreamStore::vacant::<Seat>(&world.device))
                .line_up::<Diners, seat::firm>()
                .run(serve_the_queue);
            let firms = world.download::<Firm, FirmMirror>()?;
            (0..FIRMS).for_each(|firm| assert_eq!(firms.output(firm), 0));
            Ok(())
        })
}

#[record]
pub struct WorkSlot {
    firm: Link<Firm>,
    worker: Unique<Household>,
}

struct Shifts;

impl List for Shifts {
    type Row = WorkSlot;
}

#[system(over = Household)]
fn list_shifts(household: HouseholdRow, mut shifts: Listing<Shifts>) {
    let worker = household.own();
    let mut firm = Link::<Firm>::none();
    if !worker.row().is_multiple_of(7) {
        firm = Link::<Firm>::some(Ref::<Firm>::new(worker.row() % const { FIRMS as u32 }));
    }
    shifts.list(WorkSlot { firm, worker });
}

#[system(over = Firm)]
fn rotate_shifts(mut firm: FirmRow, opening: Opening, shifts: Packed<Shifts>) {
    let queue = shifts.queue::<work_slot::firm, work_slot::worker>(firm.id().row(), opening.first);
    firm.set_output(queue.length());
    if queue.length() > 0 {
        firm.set_price(shifts.at(queue.place(0)).worker.row());
    }
}

#[test]
fn a_queue_skips_missing_links_and_rotates_by_worker_row_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    for first in [0, 1, 25, 477, HOUSEHOLDS as u32, u32::MAX] {
        Play::new(&world)
            .tune(Opening { first })
            .run(list_shifts)
            .line_up::<Shifts, work_slot::firm>()
            .run(rotate_shifts);
        let firms = world.download::<Firm, FirmMirror>()?;
        for firm in 0..FIRMS {
            let workers = (firm..HOUSEHOLDS)
                .step_by(FIRMS)
                .filter(|worker| !worker.is_multiple_of(7))
                .collect::<Vec<_>>();
            let start = workers.partition_point(|&row| row < first as usize);
            assert_eq!(firms.output(firm) as usize, workers.len());
            assert_eq!(firms.price(firm) as usize, workers[start % workers.len()]);
        }
    }
    Ok(())
}

#[test]
fn joined_lists_follow_one_another_without_gaps_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let seated = |dish: u32| {
        Play::new(&world)
            .tune(Menu { dish })
            .run(sit_down)
            .list::<Diners>()
    };
    let lists = [
        seated(1),
        StreamStore::vacant::<Seat>(&world.device),
        seated(1000),
    ];
    let joined = join::<Seat>(&world.device, &lists)?.expect("seated diners");
    let counts = Counts::full(&world.device, &joined);
    let bills = joined
        .download::<Seat>(&world.device, &counts)?
        .iter()
        .map(|seat| seat.bill as usize)
        .collect::<Vec<_>>();
    let expected = [1, 1000]
        .into_iter()
        .flat_map(|dish| (0..HOUSEHOLDS).step_by(2).map(move |row| dish + row))
        .collect::<Vec<_>>();
    assert_eq!(bills, expected);
    assert!(join::<Seat>(&world.device, &lists[1..2])?.is_none());
    Ok(())
}

pub struct Course;

impl Key for Course {
    const COUNT: KeyCount = KeyCount::Named("courses");
}

#[table]
pub struct Plate {
    portion: Indexed<Course, u32>,
    total: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Serving {
    Single,
    Double,
}

#[parameters]
struct Helping {
    #[fixed]
    serving: Serving,
    course: u32,
}

#[system(over = Plate)]
fn serve_course(mut plate: PlateRow, helping: Helping) {
    let portion = match const { helping.serving } {
        Serving::Single => 1u32,
        Serving::Double => 2u32,
    };
    let row = plate.id().row();
    plate.set_portion(
        At::<Course>::new(helping.course),
        portion * (row + helping.course),
    );
}

#[parameters]
struct Meal {
    courses: u32,
}

#[system(over = Plate)]
fn clear_plate(mut plate: PlateRow, meal: Meal) {
    let mut total = 0u32;
    for course in 0..meal.courses {
        total += plate.portion(At::<Course>::new(course));
    }
    plate.set_total(total);
}

#[test]
fn an_adopted_table_may_change_its_number_of_keys_between_plays_on_gpu() -> Result<()> {
    const PLATES: usize = 130;
    [2, 3, 2].into_iter().try_for_each(|courses: u32| {
        let mut world = scheduled(|_| {})?;
        world.open()?;
        (1..=courses).try_for_each(|courses| {
            let plates = TableStore::new(
                &world.device,
                Arc::new(Plate::schema()),
                &Extents::default().with("courses", courses),
                PLATES,
            );
            world.adopt([plates.clone()]);
            (0..courses).for_each(|course| {
                Play::new(&world)
                    .tune(Helping {
                        serving: match course {
                            0 => Serving::Double,
                            _ => Serving::Single,
                        },
                        course,
                    })
                    .run(serve_course);
            });
            Play::new(&world).tune(Meal { courses }).run(clear_plate);
            let served = PlateMirror::from(plates.download(&world.device)?);
            let portions = world.device.read(&plates.column(plate::portion::ID))?;
            (0..PLATES).for_each(|row| {
                let expected = |course: u32| match course {
                    0 => 2 * row as u32,
                    course => row as u32 + course,
                };
                assert_eq!(
                    served.total(row),
                    (0..courses).map(expected).sum::<u32>(),
                    "plate {row} of {courses} courses"
                );
                (0..courses).for_each(|course| {
                    let at = course as usize * plates.stride + row;
                    assert_eq!(portions[at], expected(course));
                });
            });
            Ok(())
        })
    })
}

#[test]
fn a_list_nobody_fills_is_named() {
    let failed = std::panic::catch_unwind(|| {
        crate::tally::Totals::default().list::<Diners>();
    });
    assert!(failed.is_err());
}

struct Crowd;

impl Sheet for Crowd {}

#[system(over = Firm, lanes = Workgroup)]
#[access(writes(stock, price), reads(Household::cash))]
fn pool_savings(mut firm: FirmRow, households: Households, group: Group, mut crowd: Fill<Crowd>) {
    let mut saved = 0u64;
    let mut held = zero();
    for row in group.split(firm.id().row(), households.count()) {
        let cash = households.at(Ref::<Household>::new(row)).cash();
        saved += cash.extract(0usize) as u64;
        held = ticks(held.extract(0usize) + 1, 0);
    }
    let total = group.sum64(saved);
    let visited = group.total(held);
    if group.leader() {
        firm.set_stock(ticks(total as u32, 0));
        firm.set_price(visited.value.extract(0usize));
        crowd.fill(0u32, visited.value);
    }
}

#[table]
pub struct Purse {
    saved: u64,
    lanes: u32,
}

#[system(over = Purse, lanes = Workgroup)]
fn collect_savings(mut purse: PurseRow, households: Households, group: Group) {
    let mut saved = 0u64;
    for row in group.split(0u32, households.count()) {
        saved += native(households.at(Ref::<Household>::new(row)).cash());
    }
    let total = group.sum64(saved);
    if group.leader() {
        purse.set_saved(total);
        purse.set_lanes(group.width());
    }
}

#[test]
fn a_row_that_works_alone_gets_the_widest_group_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let households = world.download::<Household, HouseholdMirror>()?;
    let saved = (0..HOUSEHOLDS).map(|row| households.cash(row)).sum::<u64>();
    [(1, MAX_WORKGROUP_SIZE), (3, world.device.workgroup())]
        .into_iter()
        .try_for_each(|(rows, lanes)| {
            let purses = TableStore::cleared::<Purse>(&world.device, rows);
            world.adopt([purses.clone()]);
            Play::new(&world).run(collect_savings);
            let purses = PurseMirror::from(purses.download(&world.device)?);
            (0..rows).for_each(|row| {
                assert_eq!(purses.saved(row), saved);
                assert_eq!(purses.lanes(row), lanes);
            });
            Ok(())
        })
}

#[table]
pub struct Shopper {
    spent: Ticks,
    shop: Ref<Firm>,
    visits: u32,
}

#[test]
fn a_table_filled_by_columns_holds_what_its_rows_would_on_gpu() -> Result<()> {
    const SHOPPERS: usize = 133;
    let device = device(64)?;
    let spent = |row: usize| (row as u64) << (row % 40);
    let visited = |row: usize| (row * 7 % FIRMS) as u32;
    let by_rows = TableStore::filled::<Shopper, ShopperMirror, _>(
        &device,
        0..SHOPPERS,
        |shoppers, row, shopper| {
            shoppers.set_spent(row, spent(shopper));
            shoppers.set_shop(row, visited(shopper));
        },
    );
    let by_columns = TableStore::written::<Shopper, ShopperMirror>(&device, SHOPPERS, |shoppers| {
        shoppers.fill_spent((0..SHOPPERS).map(spent));
        shoppers.fill_shop((0..SHOPPERS).map(visited));
    });
    assert_eq!(by_columns.download(&device)?, by_rows.download(&device)?);
    let shoppers = ShopperMirror::from(by_columns.download(&device)?);
    (0..SHOPPERS).for_each(|row| {
        assert_eq!(shoppers.spent(row), spent(row));
        assert_eq!(shoppers.shop(row), visited(row));
        assert_eq!(shoppers.visits(row), 0);
    });
    Ok(())
}

#[test]
fn a_group_splits_a_walk_between_its_lanes_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let cash = world.download::<Household, HouseholdMirror>()?;
    Play::new(&world).run(pool_savings);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| {
        let saved = (firm..HOUSEHOLDS).map(|row| cash.cash(row)).sum::<u64>();
        assert_eq!(firms.stock(firm), saved);
        assert_eq!(firms.price(firm) as usize, HOUSEHOLDS - firm);
    });
    Ok(())
}

#[system(over = Firm, lanes = Workgroup)]
#[access(writes(stock, price), reads(Household::cash))]
fn weigh_savings(mut firm: FirmRow, households: Households, group: Group) {
    let operations = const { Reduction::ALL.len() as u32 };
    let mut weighed = Folded::none(Code::<Reduction>::load(firm.id().row() % operations));
    let mut overflowing = Folded::none(Code::<Reduction>::of(Reduction::Sum));
    for row in group.split(firm.id().row(), households.count()) {
        weighed.add(native(households.at(Ref::<Household>::new(row)).cash()));
        overflowing.add(1u64 << 63);
    }
    let weighed = group.folded(&weighed);
    let overflowing = group.folded(&overflowing);
    if group.leader() {
        firm.set_stock(weighed.value);
        firm.set_price(overflowing.faults.bits() | weighed.faults.bits() << 16);
    }
}

#[test]
fn a_group_folds_by_an_operation_each_row_chooses_on_gpu() -> Result<()> {
    let mut world = scheduled(|_| {})?;
    world.open()?;
    let cash = world.download::<Household, HouseholdMirror>()?;
    Play::new(&world).run(weigh_savings);
    let firms = world.download::<Firm, FirmMirror>()?;
    (0..FIRMS).for_each(|firm| {
        let savings = (firm..HOUSEHOLDS).map(|row| cash.cash(row));
        let expected = match Reduction::ALL[firm % Reduction::ALL.len()] {
            Reduction::Sum => savings.sum::<u64>(),
            Reduction::Minimum => savings.min().unwrap_or(u64::MAX),
            Reduction::Maximum => savings.max().unwrap_or_default(),
        };
        assert_eq!(firms.stock(firm), expected);
        assert_eq!(firms.price(firm), FaultFlags::ARITHMETIC_OVERFLOW.bits(),);
    });
    Ok(())
}

#[table]
pub struct Stand {
    #[opening]
    lowest: Ticks,
    #[opening]
    highest: Ticks,
}

#[table]
pub struct Quoter {
    #[opening]
    stand: Ref<Stand>,
    #[opening]
    price: Ticks,
}

#[record]
pub struct Quote {
    stand: Ref<Stand>,
    price: Ticks,
}

#[system(over = Quoter)]
#[access(reads(stand, price))]
fn call_out(row: QuoterRow, mut quotes: Emit<Quote>) {
    quotes.emit(Quote {
        stand: row.stand(),
        price: row.price(),
    });
}

const STANDS: usize = 9;
const QUOTERS: usize = 5000;

fn called_price(quoter: usize) -> u64 {
    let spread = (quoter as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    match quoter % 5 {
        0 => spread,
        1 => (7 << u32::BITS) | (spread & u64::from(u32::MAX)),
        2 => spread >> 40,
        3 => u64::MAX - spread % 3,
        _ => (7 << u32::BITS) | (u64::from(u32::MAX) - spread % 2),
    }
}

#[test]
fn records_post_the_exact_lowest_and_highest_amount_to_their_row_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .table::<Stand>()
        .table::<Quoter>()
        .rows::<Stand>(STANDS)
        .rows::<Quoter>(QUOTERS);
    builder.schedule().stage(
        "quote",
        Pipeline::<Quote>::from(call_out)
            .scatter::<quote::stand, quote::price, stand::lowest>(Posting::Lowest)
            .scatter::<quote::stand, quote::price, stand::highest>(Posting::Highest),
    );
    let mut world = builder.build(device(64)?, 5)?;
    let opening = |stand: usize| 1u64 << (8 * (stand % 8));
    let mut stands = world.empty::<Stand, StandMirror>();
    (0..STANDS).for_each(|row| {
        stands.set_lowest(row, opening(row));
        stands.set_highest(row, opening(row));
    });
    world.upload::<Stand>(&stands.cells);
    let mut quoters = world.empty::<Quoter, QuoterMirror>();
    let visited = |quoter: usize| quoter * quoter % (STANDS - 1);
    (0..QUOTERS).for_each(|row| {
        quoters.set_stand(row, visited(row) as u32);
        quoters.set_price(row, called_price(row));
    });
    world.upload::<Quoter>(&quoters.cells);
    world.open()?;
    world.advance()?;
    let stands = world.download::<Stand, StandMirror>()?;
    (0..STANDS).for_each(|stand| {
        let heard = || {
            (0..QUOTERS)
                .filter(move |&quoter| visited(quoter) == stand)
                .map(called_price)
                .chain([opening(stand)])
        };
        assert_eq!(Some(stands.lowest(stand)), heard().min(), "stand {stand}");
        assert_eq!(Some(stands.highest(stand)), heard().max(), "stand {stand}");
    });
    Ok(())
}

#[value]
struct Shelves {
    words: Words,
}

impl SystemParam for Shelves {
    const VIEW: View = View::Raw;

    fn tables() -> Vec<&'static str> {
        vec![Firm::NAME]
    }

    fn fetch(unit: &Unit<'_>) -> ShelvesExpand {
        ShelvesExpand {
            words: unit
                .arguments
                .read::<Words>(Firm::NAME)
                .capture(unit.scope, Capture::Alias),
        }
    }
}

#[system(over = Firm)]
fn glance(shelves: Shelves, id: RowId) {
    const { touch_read(firm::stock::ID) };
    shelves.words.get(id.row);
}

#[system(over = Firm)]
fn peer(shelves: Shelves, id: RowId) {
    shelves.words.get(id.row);
}

#[system(over = Firm)]
fn restock(mut shelves: Shelves, id: RowId) {
    const { touch_write(firm::stock::ID) };
    shelves.words.set(id.row, 7u32);
}

#[system(over = Firm)]
fn pilfer(shelves: Shelves, id: RowId) {
    const { touch_write(firm::stock::ID) };
    shelves.words.get(id.row);
}

#[test]
fn raw_views_set_the_access_of_systems_that_list_none() -> Result<()> {
    assert_eq!(glance.spec().scope, AccessScope::Reads);
    assert_eq!(restock.spec().scope, AccessScope::Everything);
    assert_eq!(bake.spec().scope, AccessScope::Listed);
    let ordered = |build: fn(&mut Schedule)| {
        scheduled(|world| {
            build(
                world
                    .schedule()
                    .resolve_conflicts(ConflictRule::Registration),
            );
        })
        .map(|world| groups(&world))
    };
    assert_eq!(
        ordered(|schedule| {
            schedule.stage("glance", glance).stage("peer", peer);
        })?,
        [vec!["glance", "peer"]]
    );
    assert_eq!(
        ordered(|schedule| {
            schedule.stage("glance", glance).stage("restock", restock);
        })?,
        [["glance"], ["restock"]]
    );
    assert_eq!(
        ordered(|schedule| {
            schedule.stage("restock", restock).stage("eat", eat);
        })?,
        [["restock"], ["eat"]]
    );
    Ok(())
}

#[test]
fn only_a_mutable_raw_view_writes_on_gpu() -> Result<()> {
    let day = |build: fn(&mut Schedule)| -> Result<u64> {
        let mut world = scheduled(|world| build(world.schedule()))?;
        world.open()?;
        world.advance()?;
        Ok(world.download::<Firm, FirmMirror>()?.stock(0))
    };
    assert!(
        day(|schedule| {
            schedule.stage("glance", glance);
        })
        .is_ok()
    );
    assert!(
        day(|schedule| {
            schedule.stage("pilfer", pilfer);
        })
        .is_err()
    );
    Ok(())
}

struct Visits;
struct Queue;
struct Register;

impl Tally for Visits {
    type By = Firm;
}

impl Rolled for Queue {}

impl Sheet for Register {
    const COLUMNS: usize = 2;
}

#[system(over = Household)]
fn call_in(
    id: RowId,
    mut visits: Post<Visits>,
    mut queue: Enter<Queue>,
    mut register: Fill<Register>,
) {
    if !id.row.is_multiple_of(3) {
        visits.post(id.row % const { FIRMS as u32 }, id.row, 1u32);
    }
    queue.enter(ticks(id.row + 1, 0));
    register.fill(1u32, ticks(id.row, 0));
}

#[system(over = Firm)]
#[access(writes(price, output))]
fn count_visits(id: RowId, mut row: FirmRow, visits: Sums<Visits>, register: Columns<Register>) {
    row.set_price(visits.first(id.row) + register.total(0u32).extract(0usize));
    row.set_output(visits.second(id.row) + register.total(1u32).extract(0usize));
}

#[system(over = Household)]
#[access(writes(staff))]
fn serve_queue(id: RowId, mut row: HouseholdRow, queue: Shares<Queue>) {
    row.set_staff(queue.share(id.row, ticks(7777, 0)).extract(0usize));
}

#[test]
fn a_series_hands_totals_from_one_system_to_the_next_on_gpu() -> Result<()> {
    let mut world = scheduled(|world| {
        world.schedule().stage(
            "visit",
            Series::of(call_in).then(count_visits).then(serve_queue),
        );
    })?;
    world.open()?;
    (0..2).try_for_each(|_| world.advance().map(|_| ()))?;
    let firms = world.download::<Firm, FirmMirror>()?;
    let visitors =
        |firm: usize| (0..HOUSEHOLDS).filter(move |row| row % 3 != 0 && row % FIRMS == firm);
    let registered = (0..HOUSEHOLDS).sum::<usize>();
    (0..FIRMS).for_each(|firm| {
        assert_eq!(firms.price(firm) as usize, visitors(firm).sum::<usize>());
        assert_eq!(
            firms.output(firm) as usize,
            visitors(firm).count() + registered
        );
    });
    let households = world.download::<Household, HouseholdMirror>()?;
    let total = HOUSEHOLDS * (HOUSEHOLDS + 1) / 2;
    let through = |rows: usize| rows * (rows + 1) / 2 * 7777 / total;
    (0..HOUSEHOLDS).for_each(|row| {
        assert_eq!(
            households.staff(row) as usize,
            through(row + 1) - through(row),
            "row {row}"
        );
    });
    Ok(())
}

#[test]
fn a_series_refuses_totals_that_nothing_posted_first() {
    let late = refusal(scheduled(|world| {
        world
            .schedule()
            .stage("visit", Series::of(count_visits).then(call_in));
    }));
    assert!(
        late.starts_with("count_visits reads the tally")
            && late.ends_with("which no earlier pass of visit posts"),
        "{late}"
    );
}
