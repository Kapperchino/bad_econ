use crate::{
    employers::{Compensation, Hangings, Verdict, Verdicts},
    rules::{Chance, LaborRules, MILLION, below},
};
use bad_econ_agents::{
    households::{food::HouseholdRation, team},
    public::earner::able_workers,
};
use bad_econ_core::{
    system,
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::labor::{Dispute, EmployerTactic, UnionStanding};
use bad_econ_domain::{Parting, codes::word_codes};
use bad_econ_world::{
    business::shift_minutes,
    host::Control,
    labor::Workplace,
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor},
    *,
};

const LONGEST_HOLDOUT: u32 = 60;
const SAVINGS_DAYS: u32 = 7;
const STRIKE_TERM: u32 = 2;
const OUTRAGE: u32 = 300;
const GRIEVANCE_MEMORY: u32 = 7;
const LIVING_COST: u32 = 1600;

#[derive(CubeType)]
struct Hand {
    household: ActorView,
    employer: ActorView,
    worker: u32,
    firm: u32,
    crew: u32,
    staff: u32,
    firms: u32,
    able: bool,
    hired: bool,
    standing: Code<UnionStanding>,
}

#[derive(CubeType)]
struct Canvass {
    standing: Code<UnionStanding>,
    parting: u32,
    reason: Code<Parting>,
}

#[cube]
impl Hand {
    fn at(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        actors: &Actors,
        household: ActorView,
    ) -> Self {
        let job = household.job().extract(LOW_WORD);
        let firm = assigned_row(job);
        let able = able_workers(config, &household) > 0;
        let employer = actors.at(Ref::<Actor>::new(firm));
        let business = profiles.at(Ref::new(firm));
        let hired = job > 0
            && able
            && employer
                .code::<EnterpriseState>()
                .before(EnterpriseState::Liquidating);
        Hand {
            worker: household.id().row(),
            firm,
            crew: team(config, &household),
            staff: min(team(config, &household), max(business.capacity(), 1)),
            firms: business.firms(),
            able,
            hired,
            standing: household.code::<UnionStanding>(),
            household,
            employer,
        }
    }

    fn organized(&self) -> bool {
        self.hired
            && (self.standing.is(UnionStanding::Member)
                || self.standing.is(UnionStanding::Striking))
    }

    fn key(&self, config: &EconomyConfig) -> u32 {
        max(self.firm, config.first_firm) - config.first_firm
    }

    fn daily_bread(&self) -> u64 {
        u64::cast_from(HouseholdRation::of(&self.household).minimum())
            * u64::cast_from(self.household.food_price().extract(LOW_WORD))
    }

    fn fund_share(&self) -> u64 {
        let members = max(self.employer.union_members().extract(LOW_WORD), self.staff);
        quotient(native(self.employer.strike_fund()), u64::cast_from(members))
            * u64::cast_from(self.staff)
    }

    fn strike_pay(&self) -> u64 {
        min(self.fund_share(), self.daily_bread())
    }

    fn daily_wages(&self, config: &EconomyConfig) -> u64 {
        u64::cast_from(self.employer.wage().extract(LOW_WORD))
            * u64::cast_from(shift_minutes(config, &self.employer))
            * u64::cast_from(self.staff)
    }

    fn endurance(&self) -> u32 {
        let bread = max(self.daily_bread(), 1);
        let means = native(self.household.cash()) + self.fund_share();
        u32::cast_from(min(quotient(means, bread), u64::cast_from(LONGEST_HOLDOUT)))
    }

    fn grievance(&self) -> u32 {
        let scale = u64::cast_from(POLICY_SCALE);
        let cost = quotient(self.daily_bread() * u64::cast_from(LIVING_COST), scale);
        let income = quotient(native(self.household.income_forecast()), scale);
        let hardship = u32::cast_from(quotient((cost - min(cost, income)) * scale, max(cost, 1)));
        let care = (self.employer.equipment_condition().extract(LOW_WORD)
            + self.employer.safety_provision().extract(LOW_WORD))
            / 2;
        let danger = select(self.hired, POLICY_SCALE - min(care, POLICY_SCALE), 0);
        let felt = (2 * hardship + self.household.fatigue().extract(LOW_WORD) + danger) / 4;
        (self.household.grievance().extract(LOW_WORD) * (GRIEVANCE_MEMORY - 1) + felt)
            / GRIEVANCE_MEMORY
    }

    fn canvassed(&self, config: &EconomyConfig, rules: &LaborRules, grievance: u32) -> Canvass {
        let density = density(
            self.employer.union_members().extract(LOW_WORD),
            self.employer.workforce().extract(LOW_WORD),
        );
        let intimidation = self.employer.intimidation().extract(LOW_WORD);
        let joining = select(
            self.hired && self.standing.is(UnionStanding::Unorganized),
            rules.turnout(
                config,
                self.worker,
                self.crew,
                rules.joining(grievance, density, intimidation),
                Chance::Joining,
            ),
            0,
        );
        let quitting = select(
            self.hired && self.standing.is(UnionStanding::Member),
            rules.turnout(
                config,
                self.worker,
                self.crew,
                rules.leaving(grievance, intimidation),
                Chance::Leaving,
            ),
            0,
        );
        let pardoned = select(
            self.standing.is(UnionStanding::Blacklisted),
            rules.turnout(
                config,
                self.worker,
                self.crew,
                MILLION / rules.blacklist_days,
                Chance::Pardon,
            ),
            0,
        );
        let leaving = quitting + pardoned;
        let stranded = self.standing.is(UnionStanding::Striking) && !self.hired;
        let whole = joining + leaving == self.crew;
        Canvass {
            standing: Code::<UnionStanding>::select(
                (whole && leaving > 0) || !self.able,
                Code::<UnionStanding>::of(UnionStanding::Unorganized),
                Code::<UnionStanding>::select(
                    (whole && joining > 0) || stranded,
                    Code::<UnionStanding>::of(UnionStanding::Member),
                    self.standing,
                ),
            ),
            parting: select(whole || !self.able, 0, joining + leaving),
            reason: Code::<Parting>::select(
                joining > 0,
                Code::<Parting>::of(Parting::Joining),
                Code::<Parting>::of(Parting::Leaving),
            ),
        }
    }

    fn informed_on(&self, config: &EconomyConfig, rules: &LaborRules) -> u32 {
        let busted = self.organized()
            && Workplace::of(&self.employer)
                .tactic
                .is(EmployerTactic::Bust)
            && !rules.protects(config, self.worker);
        let informed = rules.turnout(
            config,
            self.worker,
            self.crew,
            rules.informers * (MILLION / POLICY_SCALE),
            Chance::Informing,
        );
        select(busted, informed, 0)
    }
}

#[cube]
pub(crate) fn density(members: u32, workforce: u32) -> u32 {
    min(members * POLICY_SCALE / max(workforce, 1), POLICY_SCALE)
}

pub(crate) struct UnionRoll;
pub(crate) struct Anger;
pub(crate) struct Stamina;
pub(crate) struct Toll;
pub(crate) struct Contributions;

impl Tally for UnionRoll {
    type By = LaterActor;
}

impl Tally for Anger {
    type By = LaterActor;
}

impl Tally for Stamina {
    type By = LaterActor;
}

impl Tally for Contributions {
    type By = LaterActor;
}

impl Tally for Toll {
    type By = LaterActor;
}

#[system(over = Actor)]
pub(crate) fn canvass_workers(
    mut worker: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    rules: LaborRules,
    mut roll: Post<UnionRoll>,
    mut anger: Post<Anger>,
    mut stamina: Post<Stamina>,
) {
    if profiles.at(Ref::beside(worker.id())).kind().is_household() {
        let visited = Hand::at(&config, &profiles, &actors, worker.view());
        let grievance = visited.grievance();
        let canvass = visited.canvassed(&config, &rules, grievance);
        worker.set_grievance(ticks(grievance, 0));
        worker.set_code(canvass.standing);
        if canvass.parting > 0 {
            worker.set_parting_workers(ticks(canvass.parting, 0));
            worker.set_code(canvass.reason);
        }
        let hand = Hand::at(&config, &profiles, &actors, worker.view());
        if hand.hired {
            let members = select(hand.organized(), hand.staff, 0);
            let key = hand.key(&config);
            roll.post(key, hand.staff, members);
            anger.post_amount(key, times32(members, grievance));
            stamina.post_amount(key, times32(members, hand.endurance()));
        }
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum Fate {
        Unchanged = 0,
        Walkout = 1 => WALKOUT,
        Surrender = 2 => SURRENDER,
        Return = 3 => RETURN,
        Dismissal = 4 => DISMISSAL,
    }
}

#[cube]
impl Hand {
    fn fate(&self, config: &EconomyConfig, rules: &LaborRules) -> Code<Fate> {
        let place = Workplace::of(&self.employer);
        let organized = self.organized();
        let struck = organized && place.struck();
        let fed = native(self.household.cash()) + self.strike_pay() >= self.daily_bread();
        let back = organized && self.standing.is(UnionStanding::Striking) && !place.struck();
        let beaten = back
            && place.dispute.is(Dispute::Defeat)
            && place.tactic.is_not(EmployerTactic::Tolerate);
        let informed_on = self.informed_on(config, rules) == self.crew;
        let resolved = Code::<Fate>::select(
            (beaten && !rules.protects(config, self.worker)) || informed_on,
            Code::<Fate>::of(Fate::Dismissal),
            Code::<Fate>::select(
                back,
                Code::<Fate>::of(Fate::Return),
                Code::<Fate>::of(Fate::Unchanged),
            ),
        );
        Code::<Fate>::select(
            struck,
            Code::<Fate>::select(
                fed,
                Code::<Fate>::of(Fate::Walkout),
                Code::<Fate>::of(Fate::Surrender),
            ),
            resolved,
        )
    }

    fn dues(&self, config: &EconomyConfig, rules: &LaborRules) -> u64 {
        let dues = quotient(
            self.daily_wages(config) * u64::cast_from(rules.dues),
            u64::cast_from(POLICY_SCALE),
        );
        let bread = self.daily_bread();
        let spared = native(self.household.cash()) >= dues + bread * u64::cast_from(SAVINGS_DAYS);
        let wanting = self.fund_share() < bread * u64::cast_from(LONGEST_HOLDOUT);
        select(spared && wanting, dues, 0u64)
    }

    fn targeted(&self, config: &EconomyConfig, rules: &LaborRules) -> bool {
        let members = max(
            self.employer.union_members().extract(LOW_WORD) / self.firms,
            1,
        );
        Workplace::of(&self.employer)
            .tactic
            .is(EmployerTactic::Murder)
            && below(rules.draw(config, self.worker, Chance::Killing), members) < self.staff
    }
}

#[cube]
fn lose_job(worker: &mut ActorRow) {
    worker.set_job(ticks(0, 0));
    worker.set_job_days_remaining(ticks(0, 0));
    worker.set_code(Code::<UnionStanding>::of(UnionStanding::Blacklisted));
}

#[cube]
fn down_tools(worker: &mut ActorRow) {
    let days = worker.job_days_remaining().extract(LOW_WORD);
    worker.set_job_days_remaining(ticks(max(days, STRIKE_TERM), 0));
    worker.set_time(ticks(0, 0));
    worker.set_code(Code::<UnionStanding>::of(UnionStanding::Striking));
}

#[system(over = Actor)]
pub(crate) fn take_sides(
    mut worker: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    rules: LaborRules,
    mut toll: Post<Toll>,
    mut contributions: Post<Contributions>,
) {
    if profiles.at(Ref::beside(worker.id())).kind().is_household() {
        let hand = Hand::at(&config, &profiles, &actors, worker.view());
        let cash = native(worker.cash());
        let informed = hand.informed_on(&config, &rules);
        let mut moved = 0u64;
        if informed > 0 && informed < hand.crew {
            worker.set_parting_workers(ticks(informed, 0));
            worker.set_code(Code::<Parting>::of(Parting::Dismissed));
        }
        match hand.fate(&config, &rules).bits() {
            Fate::WALKOUT => {
                moved = hand.strike_pay();
                worker.set_cash(narrowed(cash + moved));
                down_tools(&mut worker);
            }
            Fate::SURRENDER => {
                worker.set_code(Code::<UnionStanding>::of(UnionStanding::Unorganized));
            }
            Fate::RETURN => {
                worker.set_code(Code::<UnionStanding>::of(UnionStanding::Member));
            }
            Fate::DISMISSAL => {
                lose_job(&mut worker);
            }
            _ => {
                moved = select(hand.organized(), hand.dues(&config, &rules), 0u64);
                worker.set_cash(narrowed(cash - moved));
            }
        }
        let remaining = Hand::at(&config, &profiles, &actors, worker.view());
        let victims = u32::cast_from(remaining.organized() && remaining.targeted(&config, &rules));
        worker.set_marked_workers(ticks(victims, 0));
        if hand.organized() {
            toll.post(hand.key(&config), victims, 0u32);
            contributions.post_amount(hand.key(&config), narrowed(moved));
        }
    }
}

#[system(over = Actor)]
pub(crate) fn mourn(
    mut household: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    verdicts: Sums<Verdicts>,
    compensations: Sums<Compensation>,
    hangings: Sums<Hangings>,
) {
    if profiles
        .at(Ref::beside(household.id()))
        .kind()
        .is_household()
    {
        let hand = Hand::at(&config, &profiles, &actors, household.view());
        let key = hand.key(&config);
        let outraged = hand.hired && Code::<Verdict>::load(verdicts.first(key)).is(Verdict::Hanged);
        let killed = household.marked_workers().extract(LOW_WORD);
        if outraged {
            let awarded = ticks(compensations.first(key), compensations.second(key));
            let compensation = times(awarded, killed).record(&mut control.words);
            household.add_cash(compensation);
            let grievance = household.grievance().extract(LOW_WORD);
            household.set_grievance(ticks(min(grievance + OUTRAGE, POLICY_SCALE), 0));
        }
        let hanged = min(hangings.first(household.id().row()), 1);
        household.set_marked_workers(ticks(killed + hanged, 0));
    }
}
