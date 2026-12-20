use crate::*;
use anyhow::Result;
use bad_econ_compute::gpu::control::ControlWords;
use bad_econ_core::{
    list::{List, Listed},
    operator::harvest,
    parameters,
    play::Play,
    record, system,
    system::{Group, System},
    table::Ref,
};
use bad_econ_domain::ledger::Decision;
use bad_econ_world::{
    host::{Control, EconomyHost},
    subsystem::Trace,
    tables::{Actor, Nation},
};
use std::collections::BTreeMap;

#[parameters]
pub(super) struct Rotation {
    start: u32,
}

#[record]
pub struct Turnout {
    orders: u32,
}

pub(super) struct Turnouts;

impl List for Turnouts {
    type Row = Turnout;
}

#[record]
pub struct Verdict {
    worker: Ref<Actor>,
    accepted: u32,
}

pub(super) struct Verdicts;

impl List for Verdicts {
    type Row = Verdict;
}

#[system(over = Nation, lanes = Workgroup)]
pub(super) fn count_orders(mut control: Control, turnouts: Listed<Turnouts>, group: Group) {
    let mut orders = 0u32;
    let mut longest = 0u32;
    for firm in group.split(0u32, turnouts.capacity()) {
        if turnouts.holds(firm) {
            let turnout = turnouts.at(firm);
            orders += turnout.orders;
            longest = max(longest, turnout.orders);
        }
    }
    let orders = group.sum(orders);
    let longest = group.maximum(longest);
    if group.leader() {
        control.words[COMPLETED_WORD] += orders;
        control.words[PROGRESS_WORD] = max(control.words[PROGRESS_WORD], longest);
    }
}

pub type Decisions = BTreeMap<u32, Decision>;

pub(super) fn decisions(
    host: &EconomyHost<'_>,
    day: &Play<'_, EconomyHost<'_>>,
    trace: Trace,
    report: impl System,
) -> Result<Decisions> {
    match trace {
        Trace::Discard => Ok(Decisions::new()),
        Trace::Record => {
            ControlWords::record(host.device(), host.control())?.faults()?;
            day.run(report);
            Ok(harvest::<Verdict>(host.device(), &day.list::<Verdicts>())?
                .into_iter()
                .map(|placed| {
                    let decision = match placed.record.accepted {
                        0 => Decision::Rejected,
                        _ => Decision::Accepted,
                    };
                    (placed.record.worker, decision)
                })
                .collect())
        }
    }
}
