use crate::{
    employers::{Calls, Compensation, Hangings, Hunts, Verdict, Verdicts, Watch},
    rules::{Chance, LaborRules, MILLION, below},
};
use bad_econ_agents::{
    households::{food::HouseholdRation, team},
    public::earner::able_workers,
};
use bad_econ_core::{
    groups, system,
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::labor::{EmployerTactic, UnionStanding};
use bad_econ_domain::{Parting, codes::word_codes};
use bad_econ_world::{
    business::shift_minutes,
    host::Control,
    tables::{Actor, ActorRow, ActorView, Actors, LaterActor},
    *,
};

const LONGEST_HOLDOUT: u32 = 60;
const SAVINGS_DAYS: u32 = 7;
const STRIKE_TERM: u32 = 2;
const GRIEVANCE_MEMORY: u32 = 7;
const LIVING_COST: u32 = 1600;

#[derive(CubeType)]
struct Hand {
    household: ActorView,
    employer: ActorView,
    worker: u32,
    firm: u32,
    heads: u32,
    crew: u32,
    members: u32,
    staff: u32,
    able: bool,
    hired: bool,
    standing: Code<UnionStanding>,
}

#[derive(CubeType)]
struct Canvass {
    standing: Code<UnionStanding>,
    members: u32,
    pardoned: u32,
}

#[cube]
pub(crate) fn portion(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(quotient(
        u64::cast_from(amount) * u64::cast_from(part),
        u64::cast_from(whole),
    ))
}

#[cube]
fn members_in(household: &ActorView, crew: u32) -> u32 {
    match household.code::<UnionStanding>().bits() {
        UnionStanding::STRIKING_WORD => crew,
        UnionStanding::BLACKLISTED_WORD => 0u32,
        _ => min(household.union_members().extract(LOW_WORD), crew),
    }
}

#[cube]
fn heads(config: &EconomyConfig, household: &ActorView) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(household.living_members().extract(LOW_WORD), 1),
        HouseholdMembers::Single => u32::new(1),
    }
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
        let crew = team(config, &household);
        let hired = job > 0
            && able
            && employer
                .code::<EnterpriseState>()
                .before(EnterpriseState::Liquidating);
        Hand {
            worker: household.id().row(),
            firm,
            heads: heads(config, &household),
            crew,
            members: members_in(&household, crew),
            staff: min(crew, max(business.capacity(), 1)),
            able,
            hired,
            standing: household.code::<UnionStanding>(),
            household,
            employer,
        }
    }

    fn organized(&self) -> bool {
        self.hired && self.members > 0
    }

    fn on_staff(&self, workers: u32) -> u32 {
        select(self.hired, portion(workers, self.staff, self.crew), 0)
    }

    fn organized_staff(&self) -> u32 {
        self.on_staff(self.members)
    }

    fn share_of(&self, amount: u64, workers: u32) -> u64 {
        quotient(amount, u64::cast_from(self.heads)) * u64::cast_from(workers)
    }

    fn key(&self, config: &EconomyConfig) -> u32 {
        max(self.firm, config.first_firm) - config.first_firm
    }

    fn daily_bread(&self) -> u64 {
        u64::cast_from(HouseholdRation::of(&self.household).minimum())
            * u64::cast_from(self.household.food_price().extract(LOW_WORD))
    }

    fn members_bread(&self) -> u64 {
        self.share_of(self.daily_bread(), self.members)
    }

    fn members_cash(&self) -> u64 {
        self.share_of(native(self.household.cash()), self.members)
    }

    fn fund_share(&self) -> u64 {
        let own = self.organized_staff();
        let members = max(max(self.employer.union_members().extract(LOW_WORD), own), 1);
        quotient(native(self.employer.strike_fund()), u64::cast_from(members)) * u64::cast_from(own)
    }

    fn strike_pay(&self) -> u64 {
        min(self.fund_share(), self.members_bread())
    }

    fn daily_wages(&self, config: &EconomyConfig) -> u64 {
        u64::cast_from(self.employer.wage().extract(LOW_WORD))
            * u64::cast_from(shift_minutes(config, &self.employer))
            * u64::cast_from(self.organized_staff())
    }

    fn endurance(&self) -> u32 {
        let bread = max(self.members_bread(), 1);
        let means = self.members_cash() + self.fund_share();
        u32::cast_from(min(quotient(means, bread), u64::cast_from(LONGEST_HOLDOUT)))
    }

    fn grievance(&self) -> u32 {
        let scale = u64::cast_from(POLICY_SCALE);
        let bread = self.share_of(self.daily_bread(), self.crew);
        let cost = quotient(bread * u64::cast_from(LIVING_COST), scale);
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
        let even = density(
            self.employer.union_members().extract(LOW_WORD),
            self.employer.workforce().extract(LOW_WORD),
        );
        let density = even - min(self.employer.union_clustering().extract(LOW_WORD), even);
        let intimidation = self.employer.intimidation().extract(LOW_WORD);
        let on_the_job = self.hired && self.standing.is(UnionStanding::Working);
        let joining = rules.turnout(
            config,
            self.worker,
            select(on_the_job, self.crew - self.members, 0),
            rules.joining(grievance, density, intimidation),
            Chance::Joining,
        );
        let quitting = rules.turnout(
            config,
            self.worker,
            select(on_the_job, self.members, 0),
            rules.leaving(grievance, intimidation),
            Chance::Leaving,
        );
        let pardoned = rules.detachment(
            config,
            self.worker,
            select(
                self.standing.is(UnionStanding::Blacklisted) && self.able,
                self.crew,
                0,
            ),
            MILLION / rules.blacklist_days,
            Chance::Pardon,
        );
        let stranded = self.standing.is(UnionStanding::Striking) && !self.hired;
        let cleared = pardoned == self.crew;
        Canvass {
            standing: Code::<UnionStanding>::select(
                !self.able || stranded || cleared,
                Code::<UnionStanding>::of(UnionStanding::Working),
                self.standing,
            ),
            members: select(self.able, self.members + joining - quitting, 0),
            pardoned: select(cleared, 0, pardoned),
        }
    }
}

#[derive(CubeType)]
struct Front {
    tactic: Code<EmployerTactic>,
    struck: u32,
    pickets: u32,
    out: u32,
    beaten: u32,
    at_work: u32,
    called: u32,
    watched: u32,
    hunted_strikers: u32,
    hunted_workers: u32,
}

#[cube]
impl Front {
    fn at(
        employer: &ActorView,
        pickets: u32,
        calls: &Sums<Calls>,
        hunts: &Sums<Hunts>,
        watch: &Sums<Watch>,
        key: u32,
    ) -> Self {
        let struck = calls.first(key);
        let out = min(pickets, struck);
        Front {
            tactic: employer.code::<EmployerTactic>(),
            struck,
            pickets,
            out,
            beaten: calls.second(key),
            at_work: employer.union_members().extract(LOW_WORD) - out,
            called: struck - out,
            watched: watch.first(key),
            hunted_strikers: hunts.first(key),
            hunted_workers: hunts.second(key),
        }
    }
}

#[cube]
impl Hand {
    fn recalled(&self, config: &EconomyConfig, rules: &LaborRules, front: &Front) -> bool {
        self.standing.is(UnionStanding::Striking)
            && below(
                rules.draw(config, self.worker, Chance::Recall),
                front.pickets,
            ) < front.pickets - front.out
    }

    fn beaten(&self, config: &EconomyConfig, rules: &LaborRules, front: &Front) -> bool {
        self.recalled(config, rules, front)
            && front.tactic.is_not(EmployerTactic::Tolerate)
            && below(
                rules.draw(config, self.worker, Chance::Reprisal),
                front.pickets - front.out,
            ) < front.beaten
    }

    fn walkers(&self, config: &EconomyConfig, rules: &LaborRules, front: &Front) -> u32 {
        select(
            self.standing.is(UnionStanding::Striking),
            select(self.recalled(config, rules, front), 0, self.members),
            groups::turnout(
                rules.draw(config, self.worker, Chance::Walkout),
                select(self.organized(), self.members, 0),
                front.called,
                front.at_work,
            ),
        )
    }

    fn informed_on(&self, config: &EconomyConfig, rules: &LaborRules, front: &Front) -> u32 {
        let watched = self.organized() && !rules.protects(config, self.worker);
        rules.detachment(
            config,
            self.worker,
            select(watched, self.members, 0),
            portion(
                rules.informers * (MILLION / POLICY_SCALE),
                front.watched,
                max(front.at_work, 1),
            ),
            Chance::Informing,
        )
    }
}

#[cube]
pub(crate) fn density(members: u32, workforce: u32) -> u32 {
    min(members * POLICY_SCALE / max(workforce, 1), POLICY_SCALE)
}

pub(crate) struct UnionRoll;
pub(crate) struct Pickets;
pub(crate) struct Anger;
pub(crate) struct Stamina;
pub(crate) struct Toll;
pub(crate) struct Dues;
pub(crate) struct StrikePay;

impl Tally for UnionRoll {
    type By = LaterActor;
}

impl Tally for Anger {
    type By = LaterActor;
}

impl Tally for Stamina {
    type By = LaterActor;
}

impl Tally for Pickets {
    type By = LaterActor;
}

impl Tally for Dues {
    type By = LaterActor;
}

impl Tally for StrikePay {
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
    mut pickets: Post<Pickets>,
    mut anger: Post<Anger>,
    mut stamina: Post<Stamina>,
) {
    if profiles.at(Ref::beside(worker.id())).kind().is_household() {
        let visited = Hand::at(&config, &profiles, &actors, worker.view());
        let grievance = visited.grievance();
        let canvass = visited.canvassed(&config, &rules, grievance);
        worker.set_grievance(ticks(grievance, 0));
        worker.set_code(canvass.standing);
        worker.set_union_members(ticks(canvass.members, 0));
        if canvass.pardoned > 0 {
            part_with(&mut worker, canvass.pardoned, Parting::Pardoned);
        }
        let hand = Hand::at(&config, &profiles, &actors, worker.view());
        if hand.hired {
            let members = hand.organized_staff();
            let key = hand.key(&config);
            roll.post(key, hand.staff, members);
            if hand.standing.is(UnionStanding::Striking) {
                pickets.post(key, members, 0u32);
            }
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
        Breakaway = 2 => BREAKAWAY,
        Surrender = 3 => SURRENDER,
        Return = 4 => RETURN,
        Dismissal = 5 => DISMISSAL,
    }
}

#[cube]
impl Hand {
    fn fate(&self, config: &EconomyConfig, rules: &LaborRules, front: &Front) -> Code<Fate> {
        let organized = self.organized();
        let walkers = self.walkers(config, rules, front);
        let struck = organized && walkers > 0;
        let fed = self.members_cash() + self.strike_pay() >= self.members_bread();
        let back = organized && self.recalled(config, rules, front);
        let beaten = organized && self.beaten(config, rules, front);
        let informed_on = self.informed_on(config, rules, front) == self.crew;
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
                Code::<Fate>::select(
                    walkers == self.crew,
                    Code::<Fate>::of(Fate::Walkout),
                    Code::<Fate>::of(Fate::Breakaway),
                ),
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
        let bread = self.members_bread();
        let spared = self.members_cash() >= dues + bread * u64::cast_from(SAVINGS_DAYS);
        let wanting = self.fund_share() < bread * u64::cast_from(LONGEST_HOLDOUT);
        select(spared && wanting, dues, 0u64)
    }

    fn victims(&self, config: &EconomyConfig, rules: &LaborRules, front: &Front) -> Victims {
        let draw = rules.draw(config, self.worker, Chance::Killing);
        let strikers = self.on_staff(self.walkers(config, rules, front));
        Victims {
            strikers: groups::turnout(
                draw,
                strikers,
                front.hunted_strikers,
                max(front.struck, front.hunted_strikers),
            ),
            workers: groups::turnout(
                draw,
                self.organized_staff() - strikers,
                front.hunted_workers,
                max(front.at_work, front.hunted_workers),
            ),
        }
    }
}

#[derive(CubeType)]
struct Victims {
    strikers: u32,
    workers: u32,
}

#[cube]
fn part_with(worker: &mut ActorRow, workers: u32, #[comptime] reason: Parting) {
    worker.set_parting_workers(ticks(workers, 0));
    worker.set_code(Code::<Parting>::of(reason));
}

#[cube]
fn lose_job(worker: &mut ActorRow) {
    worker.set_job(ticks(0, 0));
    worker.set_job_days_remaining(ticks(0, 0));
    worker.set_union_members(ticks(0, 0));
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
    pickets: Sums<Pickets>,
    calls: Sums<Calls>,
    hunts: Sums<Hunts>,
    watch: Sums<Watch>,
    mut toll: Post<Toll>,
    mut dues: Post<Dues>,
    mut strike_pay: Post<StrikePay>,
) {
    if profiles.at(Ref::beside(worker.id())).kind().is_household() {
        let hand = Hand::at(&config, &profiles, &actors, worker.view());
        let key = hand.key(&config);
        let front = Front::at(
            &hand.employer,
            pickets.first(key),
            &calls,
            &hunts,
            &watch,
            key,
        );
        let cash = native(worker.cash());
        let informed = hand.informed_on(&config, &rules, &front);
        let mut paid = 0u64;
        let mut received = 0u64;
        if informed > 0 && informed < hand.crew {
            part_with(&mut worker, informed, Parting::Dismissed);
        }
        match hand.fate(&config, &rules, &front).bits() {
            Fate::WALKOUT => {
                received = hand.strike_pay();
                down_tools(&mut worker);
            }
            Fate::BREAKAWAY => {
                part_with(
                    &mut worker,
                    hand.walkers(&config, &rules, &front),
                    Parting::WalkingOut,
                );
            }
            Fate::SURRENDER => {
                let gone = hand.walkers(&config, &rules, &front);
                worker.set_union_members(ticks(hand.members - gone, 0));
                worker.set_code(Code::<UnionStanding>::of(UnionStanding::Working));
            }
            Fate::RETURN => {
                worker.set_code(Code::<UnionStanding>::of(UnionStanding::Working));
            }
            Fate::DISMISSAL => {
                lose_job(&mut worker);
            }
            _ => {
                paid = select(hand.organized(), hand.dues(&config, &rules), 0u64);
            }
        }
        worker.set_cash(narrowed(cash + received - paid));
        let remaining = Hand::at(&config, &profiles, &actors, worker.view());
        let victims = remaining.victims(&config, &rules, &front);
        worker.set_marked_workers(ticks(victims.strikers + victims.workers, 0));
        if hand.organized() {
            toll.post(key, victims.strikers, victims.workers);
            dues.post_amount(key, narrowed(paid));
            strike_pay.post_amount(key, narrowed(received));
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
            household.set_grievance(ticks(
                min(grievance + verdicts.second(key), POLICY_SCALE),
                0,
            ));
        }
        let hanged = min(hangings.first(household.id().row()), 1);
        household.set_marked_workers(ticks(killed + hanged, 0));
    }
}
