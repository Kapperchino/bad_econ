use super::*;
use crate::{
    Ticks, extension,
    fault::Fault,
    index::Partition,
    pipeline::{Allocating, Pipeline},
    policy::{Conserved, Consumes, Daily, Metric, Observed, Produces, Quantity, Reset},
    record, relation,
    schedule::{Cadence, ConflictRule, HostStage, StageAccess, tiled},
    stream::{Emit, Granted},
    system,
    system::{Clock, Config, Draw, Purpose},
    table,
    table::{Link, Ref},
};
use anyhow::Result;
use bad_econ_compute::{
    storage::words::{lt, ticks, times, zero},
    system::{ITEMS, Members, Tiling},
    testing::device,
};
use cubecl::prelude::*;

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
    buyer: Ref<Household>,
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
            buyer: row.id(),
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
    let mut buyer = households.at(grant.request.buyer);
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

#[test]
fn commits_add_and_remove_rows_and_rewrite_links_on_gpu() -> Result<()> {
    let mut world = open(economy())?;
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
        comptime!(crate::fault::FaultId::of::<Famine>()),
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
    let savings = world.tables["Household"].download(&world.device)?;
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

fn refusal(world: Result<World>) -> String {
    world
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default()
}

#[test]
fn the_compiler_orders_fuses_and_refuses_schedules() -> Result<()> {
    let groups = |world: &World| {
        world
            .schedule()
            .map(|schedule| schedule.groups())
            .unwrap_or_default()
    };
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
        world.schedule().stage(
            "host",
            HostStage {
                access: StageAccess::default(),
                run: Box::new(|_| Ok(())),
            },
        );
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
    let mut buyer = households.at(grant.request.buyer);
    buyer.add_bread(grant.granted);
}

#[test]
fn unfilled_orders_retry_until_every_shelf_is_empty_on_gpu() -> Result<()> {
    let mut builder = WorldBuilder::default();
    builder
        .table::<Household>()
        .table::<Firm>()
        .rows::<Household>(HOUSEHOLDS)
        .rows::<Firm>(FIRMS);
    builder.schedule().stage(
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
    let mut world = builder.build(device(64)?, 5)?;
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
    let groups = world.schedule().map(|schedule| schedule.groups());
    assert_eq!(
        groups.unwrap_or_default(),
        [["wake"], ["clear"], ["work"], ["eat"], ["clear"], ["late"]]
    );
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct Quota {
    staff: u32,
}

#[system(over = Household)]
#[access(writes(staff))]
fn assign_staff(mut row: HouseholdRow, quota: Config<Quota>) {
    row.set_staff(quota.value.staff);
}

const PROMOTED: u32 = 10;

#[system(threads)]
#[access(writes(Household::staff))]
fn promote(households: Households, members: Members) {
    if members.item < comptime!(PROMOTED) {
        let mut row = households.at(Ref::<Household>::new(members.item));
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
                tiled(promote, |world: &World| {
                    Tiling::whole(ITEMS, PROMOTED as usize, world.device.workgroup())
                }),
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
