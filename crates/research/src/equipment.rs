use super::{
    labs::{cap_packets, packets_used},
    tables::*,
};
use bad_econ_compute::storage::{
    codes::good_word_at, flags::KernelFaults, layout::LOW_WORD, words::*,
};
use bad_econ_core::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    system,
    system::Config,
    table::{At, Ref, Unique},
};
use bad_econ_domain::{Good, research::RESEARCH_SCALE};
use bad_econ_world::{
    host::{InvalidCoordinate, ResearchMismatch, raise},
    tables::{Actors, EachGood, actor},
};
use cubecl::prelude::*;

#[system(over = Machine)]
#[access(
    reads(Actor::unscaled_produced, MachineRule::firm),
    writes(produced_before, maintenance_restoration)
)]
pub fn open_machines(mut row: MachineRow, rules: MachineRules, actors: Actors) {
    let firm = rules
        .at(Ref::<MachineRule>::beside::<Machine>(row.id()))
        .firm();
    row.set_produced_before(actors.at(firm.target()).unscaled_produced());
    row.set_maintenance_restoration(0);
}

#[system(over = Stock)]
#[access(
    reads(Actor::unscaled_produced, StockRule::firm),
    writes(produced_before)
)]
pub fn open_stocks(mut row: StockRow, rules: StockRules, actors: Actors) {
    let firm = rules.at(Ref::<StockRule>::beside::<Stock>(row.id())).firm();
    row.set_produced_before(actors.at(firm.target()).unscaled_produced());
}

#[system(over = Machine)]
#[access(
    reads(
        remaining,
        condition,
        Actor::batch_crew,
        Actor::batch_work,
        Actor::labor_minutes,
        Actor::opening_minutes,
        MachineRule::downtime,
        MachineRule::firm,
        MachineRule::nameplate
    ),
    writes(Actor::plan, Actor::slots)
)]
pub fn cap_machine_plans(
    row: MachineRow,
    rules: MachineRules,
    actors: Actors,
    law: Config<WorkdayRule>,
) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    let nominal = rule.nameplate() - rule.downtime();
    let capacity = minimum(
        row.remaining(),
        ticks(row.condition() * nominal / RESEARCH_SCALE, 0),
    );
    cap_packets(&mut actors.claim(rule.firm()), &law.value, capacity);
}

#[system(over = Stock)]
#[access(
    reads(
        stock,
        Actor::batch_crew,
        Actor::batch_work,
        Actor::labor_minutes,
        Actor::opening_minutes,
        StockRule::extraction,
        StockRule::firm
    ),
    writes(Actor::plan, Actor::slots)
)]
pub fn cap_extraction_plans(
    row: StockRow,
    rules: StockRules,
    actors: Actors,
    law: Config<WorkdayRule>,
) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    cap_packets(
        &mut actors.claim(rule.firm()),
        &law.value,
        ticks(row.stock() / rule.extraction(), 0),
    );
}

#[system(over = Machine)]
#[access(
    reads(
        MachineRule::firm,
        MachineRule::maintenance_good,
        MachineRule::maintenance_ticks,
        MachineRule::restoration
    ),
    writes(consumed, maintenance_restoration, Actor::inventory),
    faults(ArithmeticOverflow)
)]
pub fn maintain_machines(mut row: MachineRow, rules: MachineRules, actors: Actors) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    let good = At::<EachGood>::new(rule.maintenance_good().bits() - good_word_at(0));
    let required = ticks(rule.maintenance_ticks(), 0);
    let mut firm = actors.claim(rule.firm());
    let available = firm.inventory(good);
    if !lt(available, required) {
        firm.set_inventory(good, minus(available, required));
        row.add_consumed(required);
        row.set_maintenance_restoration(rule.maintenance_ticks() * rule.restoration());
    }
}

#[system(over = Machine)]
#[access(
    reads(
        Actor::batch_crew,
        Actor::batches_finished,
        Actor::plan,
        Actor::slots,
        MachineRule::firm,
        MachineRule::maximum_packets,
        MachineRule::wear
    ),
    writes(remaining, condition, maintenance_restoration),
    faults(ResearchMismatch)
)]
pub fn wear_machines(mut row: MachineRow, rules: MachineRules, actors: Actors, mut faults: Faults) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    let firm = actors.at(rule.firm().target());
    let used = packets_used(&firm);
    let remaining = row.remaining();
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        lt(firm.plan(), firm.slots())
            || lt(remaining, used)
            || lt(ticks(rule.maximum_packets(), 0), used),
    );
    let wear = used.extract(LOW_WORD) * rule.wear();
    let repaired = row.condition() + row.maintenance_restoration();
    row.set_remaining(positive(remaining, used));
    row.set_condition(min(RESEARCH_SCALE, repaired - min(repaired, wear)));
    row.set_maintenance_restoration(0);
}

#[system(over = Stock)]
#[access(
    reads(
        Actor::batch_crew,
        Actor::batches_finished,
        Actor::plan,
        Actor::slots,
        StockRule::capacity,
        StockRule::extraction,
        StockRule::firm,
        StockRule::maximum_packets,
        StockRule::renewal
    ),
    writes(stock, extracted),
    faults(ArithmeticOverflow, InvalidCoordinate, ResearchMismatch)
)]
pub fn regrow_stocks(mut row: StockRow, rules: StockRules, actors: Actors, mut faults: Faults) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    let firm = actors.at(rule.firm().target());
    let used = packets_used(&firm);
    let mut raised = KernelFaults::none();
    let extracted = times(used, rule.extraction()).accumulate(&mut raised);
    let available = ticks(row.stock(), 0);
    faults.raise(
        comptime!(FaultId::of::<ResearchMismatch>()),
        lt(firm.plan(), firm.slots())
            || lt(available, extracted)
            || lt(ticks(rule.maximum_packets(), 0), used),
    );
    let remaining = positive(available, extracted).extract(LOW_WORD);
    let growth = ratio(
        ticks(remaining, 0),
        rule.renewal() * (rule.capacity() - remaining),
        rule.capacity() * RESEARCH_SCALE,
    )
    .accumulate(&mut raised);
    row.set_stock(remaining + growth.extract(LOW_WORD));
    row.add_extracted(extracted);
    raise(&mut faults, raised);
}

#[system(over = Machine)]
#[access(
    reads(consumed, MachineRule::maintenance_good),
    writes(MachineReport::consumed)
)]
pub fn report_maintenance(row: MachineRow, rules: MachineRules, reports: MachineReports) {
    let machine = row.own();
    let maintained = rules
        .at(Ref::<MachineRule>::beside::<Machine>(row.id()))
        .maintenance_good();
    let mut report = reports.claim(Unique::<MachineReport>::beside::<Machine>(machine));
    for index in 0..comptime!(Good::COUNT as u32) {
        let spent = maintained.bits() == good_word_at(index as usize);
        report.set_consumed(
            At::<EachGood>::new(index),
            select(spent, row.consumed(), zero()),
        );
    }
}
