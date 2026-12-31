use super::{
    labs::{cap_packets, packets_used},
    tables::*,
};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::{layout::LOW_WORD, words::*};
use bad_econ_core::{
    fault::{checked, reject},
    model,
    table::{At, Ref, Unique},
};
use bad_econ_domain::{Good, research::RESEARCH_SCALE};
use bad_econ_world::institutions::maintain;
use bad_econ_world::{
    host::ResearchMismatch,
    kinds::good_word_at,
    tables::{Actors, EachGood},
};

#[model]
pub fn open_machines(row: &mut Machine, rules: MachineRules, actors: Actors) {
    let firm = rules
        .at(Ref::<MachineRule>::beside::<Machine>(row.id()))
        .firm();
    row.produced_before = actors.at(firm.target()).unscaled_produced();
    row.maintenance_restoration = 0;
}

#[model]
pub fn open_stocks(row: &mut Stock, rules: StockRules, actors: Actors) {
    let firm = rules.at(Ref::<StockRule>::beside::<Stock>(row.id())).firm();
    row.produced_before = actors.at(firm.target()).unscaled_produced();
}

#[model]
pub fn cap_machine_plans(row: &Machine, rules: MachineRules, actors: Actors, law: WorkdayRule) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    let nominal = rule.nameplate() - rule.downtime();
    let capacity = minimum(
        row.remaining,
        ticks(row.condition * nominal / RESEARCH_SCALE, 0),
    );
    cap_packets(&mut actors.edit(rule.firm()), &law, capacity);
}

#[model]
pub fn cap_extraction_plans(row: &Stock, rules: StockRules, actors: Actors, law: WorkdayRule) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    cap_packets(
        &mut actors.edit(rule.firm()),
        &law,
        ticks(row.stock / rule.extraction(), 0),
    );
}

#[model]
pub fn maintain_machines(row: &mut Machine, rules: MachineRules, actors: Actors) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    let good = At::<EachGood>::new(rule.maintenance_good().bits() - good_word_at(0));
    let required = ticks(rule.maintenance_ticks(), 0);
    let mut firm = actors.edit(rule.firm());
    let available = firm.inventory(good);
    if !lt(available, required) {
        maintain(&mut firm, &mut row, good, required);
        row.maintenance_restoration = rule.maintenance_ticks() * rule.restoration();
    }
}

#[model]
pub fn wear_machines(row: &mut Machine, rules: MachineRules, actors: Actors) {
    let rule = rules.at(Ref::<MachineRule>::beside::<Machine>(row.id()));
    let firm = actors.at(rule.firm().target());
    let used = packets_used(&firm);
    let remaining = row.remaining;
    if lt(firm.plan(), firm.slots())
        || lt(remaining, used)
        || lt(ticks(rule.maximum_packets(), 0), used)
    {
        reject::<ResearchMismatch>();
    }
    let wear = used.extract(LOW_WORD) * rule.wear();
    let repaired = row.condition + row.maintenance_restoration;
    row.remaining = positive(remaining, used);
    row.condition = min(RESEARCH_SCALE, repaired - min(repaired, wear));
    row.maintenance_restoration = 0;
}

#[model]
pub fn regrow_stocks(row: &mut Stock, rules: StockRules, actors: Actors) {
    let rule = rules.at(Ref::<StockRule>::beside::<Stock>(row.id()));
    let firm = actors.at(rule.firm().target());
    let used = packets_used(&firm);
    let extracted = checked(times(used, rule.extraction()));
    let available = ticks(row.stock, 0);
    if lt(firm.plan(), firm.slots())
        || lt(available, extracted)
        || lt(ticks(rule.maximum_packets(), 0), used)
    {
        reject::<ResearchMismatch>();
    }
    let remaining = positive(available, extracted).extract(LOW_WORD);
    let growth = checked(ratio(
        ticks(remaining, 0),
        rule.renewal() * (rule.capacity() - remaining),
        rule.capacity() * RESEARCH_SCALE,
    ));
    row.stock = remaining + growth.extract(LOW_WORD);
    row.extracted += extracted;
}

#[model]
pub fn report_maintenance(row: &Machine, rules: MachineRules, reports: MachineReports) {
    let machine = row.own();
    let maintained = rules
        .at(Ref::<MachineRule>::beside::<Machine>(row.id()))
        .maintenance_good();
    let mut report = reports.edit(Unique::<MachineReport>::beside::<Machine>(machine));
    for index in 0..const { Good::COUNT as u32 } {
        let spent = maintained.bits() == good_word_at(index as usize);
        report.set_consumed(
            At::<EachGood>::new(index),
            select(spent, row.consumed, zero()),
        );
    }
}
