use super::{
    nonlinear::{PROBABILITY_SCALE, hazard},
    tables::*,
};
use bad_econ_compute::storage::{codes::Code, layout::LOW_WORD, words::*};
use bad_econ_core::{
    bitwise,
    index::Partition,
    lookup::Lookup,
    system,
    system::Res,
    table::{At, Reading, Ref, Unique},
};
use bad_econ_domain::{
    Good,
    research::{AdoptionPolicy, Consent, HAZARD_LIMIT, RESEARCH_SCALE},
};
use bad_econ_world::institutions::experiment;
use bad_econ_world::{
    business::Workday,
    tables::{ActorRow, ActorView, Actors, EachGood, Profiles},
};
use cubecl::prelude::*;

#[cube]
pub(super) fn cap_plan(firm: &mut ActorRow, capacity: Ticks) {
    let capped = minimum(firm.plan(), capacity);
    firm.set_plan(capped);
    firm.set_slots(capped);
}

#[cube]
pub(super) fn cap_packets(firm: &mut ActorRow, law: &WorkdayRule, packets: Ticks) {
    let crew = max(firm.batch_crew().extract(LOW_WORD), 1);
    let workers = Workday::within(
        law.limit,
        firm.opening_minutes().extract(LOW_WORD),
        firm.labor_minutes().extract(LOW_WORD),
        crew,
    )
    .staff(divide(packets, crew), firm.batch_work());
    cap_plan(firm, workers);
}

#[cube]
pub(super) fn packets_used(firm: &ActorView) -> Ticks {
    times(
        firm.batches_finished(),
        max(firm.batch_crew().extract(LOW_WORD), 1),
    )
    .value
}

#[derive(CubeType)]
struct Knowledge {
    discovered: u32,
    mastered: u32,
    permitted: u32,
    adopted: u32,
}

#[bitwise(mastered <= discovered, adopted <= mastered, adopted <= permitted)]
fn automatic_adoption(discovered: u32, mastered: u32, permitted: u32, adopted: u32) -> Knowledge {
    Knowledge {
        discovered,
        mastered: mastered | discovered,
        permitted,
        adopted: adopted | ((mastered | discovered) & permitted),
    }
}

#[cube]
impl Knowledge {
    fn of(lab: &LabRow) -> Knowledge {
        Knowledge {
            discovered: lab.discovered(),
            mastered: lab.mastered(),
            permitted: lab.permitted(),
            adopted: lab.adopted(),
        }
    }

    fn usable(&self) -> u32 {
        self.discovered & self.mastered & self.permitted & self.adopted
    }

    fn grants(&self, required: u32) -> bool {
        self.usable() & required == required
    }

    fn adopt(&mut self) {
        let next = automatic_adoption(self.discovered, self.mastered, self.permitted, self.adopted);
        self.mastered = next.mastered;
        self.adopted = next.adopted;
    }
}

#[system(over = Lab)]
pub fn apply_methods(
    row: LabRow,
    rules: LabRules,
    methods: Methods,
    actors: Actors,
    offered: Partition<method::lab>,
    mills: MillRule,
) {
    let lab = row.own();
    let mut owner = actors.claim(rules.at(Ref::<LabRule>::beside::<Lab>(row.id())).owner());
    let known = Knowledge::of(&row);
    for at in 0..offered.count(lab.row()) {
        let method = methods.at(offered.nth(lab.row(), at));
        if known.grants(method.requirements()) {
            if method.identity() == mills.separate_method {
                owner.set_mill_steam_access(ticks(1, 0));
            } else {
                owner.set_active_method(ticks(method.identity(), 0));
                owner.set_labor_minutes(ticks(method.labor_minutes(), 0));
                owner.set_first_input_ticks(ticks(method.first_input_ticks(), 0));
                owner.set_second_input_ticks(ticks(method.second_input_ticks(), 0));
                owner.set_output_ticks(ticks(method.output_ticks(), 0));
                owner.set_first_input(ticks(method.first_input(), 0));
                owner.set_second_input(ticks(method.second_input(), 0));
            }
        }
    }
}

#[system(over = Project)]
pub fn open_projects(mut row: ProjectRow) {
    row.set_outcome(Code::<AttemptOutcome>::of(AttemptOutcome::Idle));
}

#[system(over = Lab)]
pub fn require_mastered_methods(row: LabRow, rules: LabRules, actors: Actors) {
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let known = Knowledge::of(&row);
    if !known.grants(rule.production_requirements()) {
        cap_plan(&mut actors.claim(rule.owner()), zero());
    }
}

#[cube]
fn discovery_probability(brief: &ProjectRuleView, exposure: u32, hazards: &Hazards) -> u32 {
    let correlated =
        exposure * brief.capacity() * brief.relatedness() / (RESEARCH_SCALE * RESEARCH_SCALE);
    let mut power = u32::new(comptime!(RESEARCH_SCALE as i64));
    for _step in 0..brief.shape() {
        power = power * (RESEARCH_SCALE - correlated) / RESEARCH_SCALE;
    }
    let minimum = brief.minimum_effort();
    let scale = minimum + (brief.pioneer_effort() - minimum) * power / RESEARCH_SCALE;
    hazard(
        min(brief.labor_minutes() * RESEARCH_SCALE / scale, HAZARD_LIMIT),
        hazards,
    )
}

#[cube]
fn feasibility(
    known: &Knowledge,
    consent: Code<Consent>,
    brief: &ProjectRuleView,
    owner: &ActorRow,
    researcher: &ActorRow,
) -> Code<AttemptOutcome> {
    let outcomes = brief.outcomes();
    let mut outcome = Code::<AttemptOutcome>::of(AttemptOutcome::Failed);
    if !known.grants(brief.prerequisites())
        || known.discovered & outcomes == outcomes
        || consent.is(Consent::Withheld)
    {
        outcome.set(AttemptOutcome::Ineligible);
    }
    for index in 0..comptime!(Good::COUNT as u32) {
        let good = At::<EachGood>::new(index);
        if outcome.is(AttemptOutcome::Failed)
            && lt(owner.inventory(good), ticks(brief.inputs(good), 0))
        {
            outcome.set(AttemptOutcome::MissingResources);
        }
    }
    if outcome.is(AttemptOutcome::Failed) && lt(researcher.time(), ticks(brief.labor_minutes(), 0))
    {
        outcome.set(AttemptOutcome::NoTime);
    }
    outcome
}

#[cube]
fn teams(brief: &ProjectRuleView, firms: u32, owner: &ActorRow, researcher: &ActorRow) -> u32 {
    let effort = u64::cast_from(max(brief.labor_minutes(), 1));
    let rested = quotient(native(researcher.time()), effort);
    let mut teams = min(u64::cast_from(max(firms, 1)), rested);
    for index in 0..comptime!(Good::COUNT as u32) {
        let good = At::<EachGood>::new(index);
        let needed = u64::cast_from(max(brief.inputs(good), 1));
        let supplied = quotient(native(owner.inventory(good)), needed);
        teams = select(brief.inputs(good) > 0, min(teams, supplied), teams);
    }
    max(u32::cast_from(teams), 1)
}

#[system(over = Lab)]
pub fn attempt_discoveries(
    mut row: LabRow,
    rules: LabRules,
    projects: Projects,
    briefs: ProjectRules,
    actors: Actors,
    profiles: Profiles<Reading>,
    pursued: Partition<project_rule::lab>,
    hazards: Hazards,
    samples: Res<Lookup<Discoveries>>,
) {
    let lab = row.own();
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let mut owner = actors.claim(rule.owner());
    let mut researcher = actors.claim(rule.researcher());
    let mut known = Knowledge::of(&row);
    let automatic = rule.adoption().is_not(AdoptionPolicy::Manual);
    for at in 0..pursued.count(lab.row()) {
        let held = pursued.own(lab, at);
        let brief = briefs.at(held.target());
        let mut project = projects.claim(Unique::<Project>::beside::<ProjectRule>(held));
        let exposure = project.exposure();
        let effort = brief.labor_minutes();
        let probability = discovery_probability(&brief, exposure, &hazards);
        project.set_probability(probability);
        let mut outcome = feasibility(&known, rule.consent(), &brief, &owner, &researcher);
        if outcome.is(AttemptOutcome::Failed) {
            let firms = profiles.at(Ref::beside(owner.id())).firms();
            let teams = teams(&brief, firms, &owner, &researcher);
            for index in 0..comptime!(Good::COUNT as u32) {
                let good = At::<EachGood>::new(index);
                let used = times32(brief.inputs(good), teams);
                experiment(&mut owner, &mut row, good, used);
            }
            let minutes = times32(effort, teams);
            bad_econ_world::posting::research_time(&mut researcher.employee(), minutes);
            project.add_attempts(ticks(teams, 0));
            if samples.get().at(held.row()) < probability as f32 / PROBABILITY_SCALE as f32 {
                outcome.set(AttemptOutcome::Discovered);
                project.add_discoveries(ticks(1, 0));
                known.discovered |= brief.outcomes();
            }
        }
        project.set_outcome(outcome);
        let signal = hazard(brief.signal(), &hazards);
        project.set_exposure(exposure + (RESEARCH_SCALE - exposure) * signal / PROBABILITY_SCALE);
        if automatic {
            known.adopt();
        }
    }
    if automatic {
        known.adopt();
    }
    row.set_discovered(known.discovered);
    row.set_mastered(known.mastered);
    row.set_adopted(known.adopted);
}
