use super::{
    nonlinear::{PROBABILITY_SCALE, hazard},
    tables::*,
};
use bad_econ_compute::storage::{
    codes::{Code, code_word},
    layout::LOW_WORD,
    tiles::Words,
    words::*,
};
use bad_econ_core::{
    fault::ArithmeticOverflow,
    index::Partition,
    system,
    system::{Config, Res},
    table::{At, Reads, Ref, Unique, Writes},
};
use bad_econ_domain::{
    Good, MillModel, ProductionMethod,
    research::{AdoptionPolicy, Consent, HAZARD_LIMIT, RESEARCH_SCALE},
};
use bad_econ_world::{
    firms::Workday,
    tables::{ActorRow, ActorView, Actors, EachGood, actor},
};
use cubecl::prelude::*;

#[cube]
pub(super) fn cap_plan<A: Reads<actor::plan> + Writes<actor::plan> + Writes<actor::slots>>(
    firm: &mut ActorRow<A>,
    capacity: Ticks,
) {
    let capped = minimum(firm.plan(), capacity);
    firm.set_plan(capped);
    firm.set_slots(capped);
}

#[cube]
pub(super) fn cap_packets<
    A: Reads<actor::batch_crew>
        + Reads<actor::batch_work>
        + Reads<actor::labor_minutes>
        + Reads<actor::opening_minutes>
        + Reads<actor::plan>
        + Writes<actor::plan>
        + Writes<actor::slots>,
>(
    firm: &mut ActorRow<A>,
    law: &WorkdayRule,
    packets: Ticks,
) {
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
pub(super) fn packets_used<A: Reads<actor::batch_crew> + Reads<actor::batches_finished>>(
    firm: &ActorView<A>,
) -> Ticks {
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

#[cube]
impl Knowledge {
    fn usable(&self) -> u32 {
        self.discovered & self.mastered & self.permitted & self.adopted
    }

    fn grants(&self, required: u32) -> bool {
        self.usable() & required == required
    }

    fn adopt(&mut self) {
        self.mastered |= self.discovered;
        self.adopted |= self.mastered & self.permitted;
    }
}

#[system(over = Lab)]
#[access(
    reads(
        discovered,
        mastered,
        permitted,
        adopted,
        LabRule::owner,
        Method::first_input,
        Method::first_input_ticks,
        Method::identity,
        Method::labor_minutes,
        Method::output_ticks,
        Method::requirements,
        Method::second_input,
        Method::second_input_ticks
    ),
    writes(
        Actor::active_method,
        Actor::first_input,
        Actor::first_input_ticks,
        Actor::second_input_ticks,
        Actor::labor_minutes,
        Actor::mill_steam_access,
        Actor::output_ticks,
        Actor::second_input
    ),
    index(Partition<method::lab>)
)]
pub fn apply_methods(
    row: LabRow,
    rules: LabRules,
    methods: Methods,
    actors: Actors,
    offered: Partition<method::lab>,
    mills: Config<MillRule>,
) {
    let lab = row.own();
    let mut owner = actors.claim(rules.at(Ref::<LabRule>::beside::<Lab>(row.id())).owner());
    let known = Knowledge {
        discovered: row.discovered(),
        mastered: row.mastered(),
        permitted: row.permitted(),
        adopted: row.adopted(),
    };
    for at in 0..offered.count(lab.row()) {
        let method = methods.at(offered.nth(lab.row(), at));
        if known.grants(method.requirements()) {
            let mill = comptime!(mills.value.mills == MillModel::Historical)
                && method.identity()
                    == code_word::<ProductionMethod>(ProductionMethod::SteamMilling);
            if mill {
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
#[access(writes(outcome))]
pub fn open_projects(mut row: ProjectRow) {
    row.set_outcome(Code::<AttemptOutcome>::of(AttemptOutcome::Idle));
}

#[system(over = Lab)]
#[access(
    reads(
        discovered,
        mastered,
        permitted,
        adopted,
        LabRule::owner,
        LabRule::production_requirements
    ),
    writes(Actor::plan, Actor::slots)
)]
pub fn require_mastered_methods(row: LabRow, rules: LabRules, actors: Actors) {
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let known = Knowledge {
        discovered: row.discovered(),
        mastered: row.mastered(),
        permitted: row.permitted(),
        adopted: row.adopted(),
    };
    if !known.grants(rule.production_requirements()) {
        cap_plan(&mut actors.claim(rule.owner()), zero());
    }
}

#[cube]
fn discovery_probability<
    A: Reads<project_rule::capacity>
        + Reads<project_rule::labor_minutes>
        + Reads<project_rule::minimum_effort>
        + Reads<project_rule::pioneer_effort>
        + Reads<project_rule::relatedness>
        + Reads<project_rule::shape>,
>(
    brief: &ProjectRuleView<A>,
    exposure: u32,
    hazards: &Words,
) -> u32 {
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
fn feasibility<
    A: Reads<actor::inventory>
        + Reads<actor::time>
        + Reads<project_rule::inputs>
        + Reads<project_rule::labor_minutes>
        + Reads<project_rule::outcomes>
        + Reads<project_rule::prerequisites>,
>(
    known: &Knowledge,
    consent: Code<Consent>,
    brief: &ProjectRuleView<A>,
    owner: &ActorRow<A>,
    researcher: &ActorRow<A>,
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

#[system(over = Lab)]
#[access(
    reads(
        permitted,
        LabRule::adoption,
        LabRule::consent,
        LabRule::owner,
        LabRule::researcher,
        ProjectRule::capacity,
        ProjectRule::inputs,
        ProjectRule::labor_minutes,
        ProjectRule::minimum_effort,
        ProjectRule::outcomes,
        ProjectRule::pioneer_effort,
        ProjectRule::prerequisites,
        ProjectRule::relatedness,
        ProjectRule::shape,
        ProjectRule::signal
    ),
    writes(
        discovered,
        mastered,
        adopted,
        consumed,
        Actor::inventory,
        Actor::research_minutes,
        Actor::time,
        Project::attempts,
        Project::discoveries,
        Project::exposure,
        Project::outcome,
        Project::probability
    ),
    index(Partition<project_rule::lab>),
    faults(ArithmeticOverflow)
)]
pub fn attempt_discoveries(
    mut row: LabRow,
    rules: LabRules,
    projects: Projects,
    briefs: ProjectRules,
    actors: Actors,
    pursued: Partition<project_rule::lab>,
    hazards: Res<HazardTable>,
    samples: Res<DiscoverySamples>,
) {
    let lab = row.own();
    let rule = rules.at(Ref::<LabRule>::beside::<Lab>(row.id()));
    let hazards = hazards.get().words();
    let mut owner = actors.claim(rule.owner());
    let mut researcher = actors.claim(rule.researcher());
    let mut known = Knowledge {
        discovered: row.discovered(),
        mastered: row.mastered(),
        permitted: row.permitted(),
        adopted: row.adopted(),
    };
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
            for index in 0..comptime!(Good::COUNT as u32) {
                let good = At::<EachGood>::new(index);
                let used = ticks(brief.inputs(good), 0);
                owner.set_inventory(good, minus(owner.inventory(good), used));
                row.add_consumed(good, used);
            }
            researcher.set_time(minus(researcher.time(), ticks(effort, 0)));
            researcher.add_research_minutes(ticks(effort, 0));
            project.add_attempts(ticks(1, 0));
            if samples.get().value(held.row()) < probability as f32 / PROBABILITY_SCALE as f32 {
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
