use super::*;
use bad_econ_compute::gpu::ledger::Transfer;
use bad_econ_timing::{Batch, Bounds, Compilation, DeviceSpan, Moment, Pass, Run, Traced, Work};

const CORES: usize = 20;

fn span(began: i64, ended: i64) -> Span {
    Span {
        began: Moment::at(began),
        ended: Moment::at(ended),
    }
}

fn entry(within: usize, doing: Doing, began: i64, ended: i64) -> Option<Entry> {
    Some(Entry {
        within: Tag::at(within),
        doing,
        span: span(began, ended),
    })
}

fn scope(scope: Scope, name: &str) -> Doing {
    let name = name.to_string();
    Doing::Scope { scope, name }
}

fn launch(system: &str, rows: usize) -> Doing {
    Doing::Launch {
        system: system.to_string(),
        rows: Some(rows),
    }
}

fn pass(began: i64, ended: i64, launches: &[(usize, u64)]) -> Pass {
    let run = |&(tag, groups): &(usize, u64)| Run {
        tag: Tag::at(tag),
        work: Work::Launch { groups },
    };
    Pass {
        span: DeviceSpan { began, ended },
        runs: launches.iter().map(run).collect(),
    }
}

fn hiring() -> DayProfile {
    let entries = vec![
        entry(0, scope(Scope::Day, "day 7"), 0, 1_000_000),
        entry(1, scope(Scope::Phase, "commitment"), 0, 700_000),
        entry(2, scope(Scope::Market, "labor"), 10_000, 690_000),
        entry(3, scope(Scope::Round, "hiring round 0"), 20_000, 200_000),
        entry(4, launch("offer_jobs", 500), 30_000, 40_000),
        entry(3, scope(Scope::Round, "hiring round 1"), 200_000, 690_000),
        entry(6, launch("muster_buyers", 1_000_000), 210_000, 220_000),
        entry(6, launch("offer_jobs", 500), 220_000, 225_000),
        entry(
            6,
            Doing::Transfer(Transfer::Read { bytes: 4 }),
            230_000,
            660_000,
        ),
        entry(1, scope(Scope::Phase, "audit"), 700_000, 1_000_000),
    ];
    let batch = |passes| Batch {
        committed: Moment::at(0),
        finished: Moment::at(1_000_000),
        clock: Clock::Device,
        passes,
    };
    DayProfile::new(Trace {
        entries,
        traced: Traced {
            lanes: Vec::new(),
            lane_errors: Vec::new(),
            queue: Vec::new(),
            batches: vec![
                batch(vec![pass(50_000, 100_000, &[(5, 8)])]),
                batch(vec![pass(300_000, 600_000, &[(7, 1), (8, 8)])]),
            ],
            compilations: vec![Compilation {
                kernel: "Muster".to_string(),
                tag: Tag::at(7),
                effort: Effort::Building,
                span: span(220_000, 290_000),
            }],
            lost: 0,
        },
        clock: Bounds::EXACT,
        cores: CORES,
    })
}

#[test]
fn every_moment_of_a_day_is_busy_or_idle_for_a_reason() {
    let profile = hiring();
    let blamed = Cause::ALL.map(|cause| profile.blamed(cause));
    assert_eq!(profile.whole, span(0, 1_000_000));
    assert_eq!(profile.busy.nanoseconds(), 350_000);
    assert_eq!(profile.idle(), 650_000);
    assert_eq!(blamed.iter().sum::<i64>(), profile.idle());
    assert_eq!(profile.blamed(Cause::Compiling), 70_000);
    assert_eq!(profile.blamed(Cause::Reading), 70_000);
    assert_eq!(profile.blamed(Cause::Launching), 20_000);
    assert_eq!(profile.waited, 300_000);
}

#[test]
fn gaps_say_where_the_cpu_was_and_what_ran_next() {
    let profile = hiring();
    let told = profile
        .gaps
        .iter()
        .map(|gap| (gap.place.to_string(), gap.cause(), gap.until()))
        .collect::<Vec<_>>();
    let told = told
        .iter()
        .map(|(place, cause, until)| (place.as_str(), *cause, until.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        told,
        [
            (
                "commitment > labor > hiring round 0",
                Cause::Computing,
                "before offer_jobs"
            ),
            (
                "commitment > labor > hiring round 0",
                Cause::Computing,
                "before muster_buyers + offer_jobs"
            ),
            ("audit", Cause::Computing, "until the end"),
        ]
    );
}

#[test]
fn a_slow_round_and_its_crowded_launch_stand_out() {
    let profile = hiring();
    let place = |name: &str| {
        profile
            .places
            .iter()
            .find(|cost| cost.place.to_string().ends_with(name))
            .expect("the place is known")
    };
    assert_eq!(place("hiring round 0").busy, 50_000);
    assert_eq!(place("hiring round 1").busy, 300_000);
    assert_eq!(place("labor").busy, 350_000);
    assert_eq!(place("labor").launches, 3);
    assert_eq!(place("audit").idle, 300_000);
    let crowded = profile.crowded();
    assert_eq!(
        crowded
            .iter()
            .map(|launch| launch.to_string())
            .collect::<Vec<_>>(),
        [
            "    0.300 ms  muster_buyers: 1,000,000 rows in 1 thread group, \
             in commitment > labor > hiring round 1"
        ]
    );
    let offers = profile.systems.iter();
    let offers = offers.clone().find(|load| load.system == "offer_jobs");
    assert_eq!(
        offers.map(|load| (load.busy, load.alone)),
        Some((350_000, 50_000))
    );
}

#[test]
fn the_timeline_lines_the_gpu_up_under_the_cpu() {
    let timeline = hiring().timeline();
    let slices = |name: &str| {
        let found = timeline.trace_events.iter();
        found
            .filter(|event| event.ph == "X" && event.name == name)
            .map(|event| (event.pid, event.ts, event.dur))
            .collect::<Vec<_>>()
    };
    assert_eq!(slices("day 7"), [(1, 0.0, 1_000.0)]);
    assert_eq!(
        slices("hiring round 1"),
        [(1, 200.0, 490.0), (2, 300.0, 300.0)]
    );
    assert_eq!(slices("building muster_buyers"), [(1, 220.0, 70.0)]);
    assert_eq!(slices("muster_buyers + offer_jobs"), [(2, 300.0, 300.0)]);
}

#[test]
fn a_day_that_starts_over_says_so() {
    let day = || scope(Scope::Day, "day 1");
    let profile = DayProfile::new(Trace {
        entries: vec![entry(0, day(), 0, 10), entry(0, day(), 12, 30)],
        traced: Traced::default(),
        clock: Bounds::EXACT,
        cores: CORES,
    });
    let report = profile.to_string();
    assert!(report.starts_with("day 1 took"));
    assert!(report.contains("a day started over 1 time because its tables ran out of room"));
}
