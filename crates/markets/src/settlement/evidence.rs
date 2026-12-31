use crate::*;
use anyhow::Result;
use bad_econ_core::{
    list::{List, Listed},
    model,
    operator::harvest,
    parameters,
    play::Play,
    record,
    system::System,
    table::Ref,
};
use bad_econ_domain::ledger::Decision;
use bad_econ_world::{
    host::Control,
    subsystem::Trace,
    tables::{Actor, Nation},
    world::World,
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

#[model(Nation)]
pub(super) fn count_orders(mut control: Control, turnouts: Listed<Turnouts>) {
    let orders = turnouts.iter().map(|turnout| turnout.orders).sum::<u32>();
    let longest = turnouts.iter().map(|turnout| turnout.orders).max();
    control.words[COMPLETED_WORD] += orders;
    control.words[PROGRESS_WORD] = max(control.words[PROGRESS_WORD], longest.key_or(0));
}

pub type Decisions = BTreeMap<u32, Decision>;

pub(super) fn decisions(
    world: &World,
    day: &Play<'_>,
    trace: Trace,
    report: impl System,
) -> Result<Decisions> {
    match trace {
        Trace::Discard => Ok(Decisions::new()),
        Trace::Record => {
            world.check()?;
            day.run(report);
            Ok(harvest::<Verdict>(&world.device, &day.list::<Verdicts>())?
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
