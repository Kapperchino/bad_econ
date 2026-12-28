use crate::{
    chapters::{Local, Muster, Roster, Site, Staff, Standing, hunt, hunted},
    rules::{Chance, LaborRules, MILLION},
    workers::{Anger, Dues, Pickets, Stamina, StrikePay, Toll, UnionRoll, density, portion},
};
use bad_econ_core::{
    groups::turnout,
    system,
    system::RowId,
    tally::{Post, Sums, Tally},
};
use bad_econ_domain::{
    codes::word_codes,
    labor::{Dispute, EmployerTactic},
};
use bad_econ_world::{
    business::shift_minutes,
    tables::{Actor, ActorRow, ActorView, Chapters, LaterActor},
    *,
};

const COOLING_DAYS: u32 = 30;
const GALLOWS_DAYS: u32 = 3650;
const TERROR: u32 = 300;
const RUMOR: u32 = 200;
const RUMOR_FADES: u32 = 2;
const OUTRAGE: u32 = 300;
const PRESSURE: u32 = 300;
const PRESSURE_MEMORY: u32 = 14;

word_codes! {
    #[derive(Clone, Copy)]
    enum Development {
        Quiet = 0,
        Walkout = 1 => WALKOUT,
        Settlement = 2 => SETTLEMENT,
        Collapse = 3 => COLLAPSE,
        Expiry = 4 => EXPIRY,
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    pub(crate) enum Verdict {
        Nobody = 0 => NOBODY,
        Unsolved = 1,
        Hanged = 2,
    }
}

pub(crate) struct Verdicts;
pub(crate) struct Compensation;
pub(crate) struct Calls;
pub(crate) struct Hunts;
pub(crate) struct Watch;

impl Tally for Verdicts {
    type By = LaterActor;
}

impl Tally for Compensation {
    type By = LaterActor;
}

impl Tally for Calls {
    type By = LaterActor;
}

impl Tally for Hunts {
    type By = LaterActor;
}

impl Tally for Watch {
    type By = LaterActor;
}

#[cube]
fn fraction(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(quotient_up(
        u64::cast_from(amount) * u64::cast_from(part),
        u64::cast_from(whole),
    ))
}

#[cube]
fn tallied(
    profile: &ProfileView<Reading>,
    firm: &ActorView,
    roll: &Sums<UnionRoll>,
    pickets: &Sums<Pickets>,
    anger: &Sums<Anger>,
    stamina: &Sums<Stamina>,
    row: u32,
) -> Local {
    let members = roll.second(row);
    Local {
        firms: profile.firms(),
        staff: Staff::of(profile, firm, roll.first(row)),
        members,
        pickets: pickets.first(row),
        grievance: divide(anger.amount(row), max(members, 1)).extract(LOW_WORD),
        endurance: divide(stamina.amount(row), max(members, 1)).extract(LOW_WORD),
    }
}

#[cube]
fn term(days: u32, firms: u32, all: u32) -> u32 {
    max(fraction(days, min(firms, all), all), 1)
}

#[derive(CubeType, Clone, Copy)]
struct Owner {
    hostile: bool,
    ruthless: bool,
}

#[cube]
impl Owner {
    fn of(config: &EconomyConfig, rules: &LaborRules, household: u32) -> Self {
        let temper = rules.temper(config, household);
        Owner {
            hostile: temper < rules.hostile_owners,
            ruthless: temper < rules.ruthless_owners,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct Stakes {
    ask: u32,
    leverage: u32,
    concession: u64,
    holdout: u64,
    affordable: bool,
}

#[cube]
impl Stakes {
    fn weigh(
        config: &EconomyConfig,
        firm: &ActorView,
        rules: &LaborRules,
        roster: &Roster,
        site: &Site,
        standing: &Standing,
        owner: &Owner,
    ) -> Self {
        let local = roster.local;
        let wage = max(firm.wage().extract(LOW_WORD), 1);
        let ask = standing.demand(firm, rules);
        let raise = (max(ask, wage) - wage) * POLICY_SCALE / wage;
        let elapsed = select(standing.struck(), standing.days, 0);
        let missing = select(
            standing.struck(),
            portion(
                firm.slots().extract(LOW_WORD),
                site.firms,
                max(roster.struck_firms, 1),
            ),
            portion(firm.plan().extract(LOW_WORD), site.firms, local.firms),
        );
        let expected = select(owner.hostile, elapsed, max(elapsed, local.endurance));
        let leverage = min(missing, standing.members);
        let payroll = u64::cast_from(ask)
            * u64::cast_from(shift_minutes(config, firm))
            * u64::cast_from(local.staff.workers);
        Stakes {
            ask,
            leverage,
            concession: u64::cast_from(raise * rules.agreement_days) * u64::cast_from(site.staff),
            holdout: u64::cast_from(leverage)
                * u64::cast_from(POLICY_SCALE)
                * u64::cast_from(expected),
            affordable: native(firm.cash()) >= payroll,
        }
    }

    fn concedes(&self) -> bool {
        self.affordable && self.concession <= self.holdout
    }

    fn worth_killing_for(&self, rules: &LaborRules, exposure: u32, firms: u32) -> bool {
        let penalty = u64::cast_from(comptime!(GALLOWS_DAYS) + rules.compensation_days)
            * u64::cast_from(POLICY_SCALE)
            * u64::cast_from(firms);
        self.concession * u64::cast_from(POLICY_SCALE - exposure)
            > penalty * u64::cast_from(exposure)
    }

    fn development(
        &self,
        rules: &LaborRules,
        site: &Site,
        standing: &Standing,
        grievance: u32,
    ) -> Code<Development> {
        let quiet = Code::<Development>::of(Development::Quiet);
        let expiry = Code::<Development>::of(Development::Expiry);
        let settlement = Code::<Development>::of(Development::Settlement);
        let expired = standing.days == 0;
        let collapsed = !standing.organized(rules, site);
        let word = match standing.dispute {
            Dispute::PEACE_WORD => Code::<Development>::select(
                !collapsed && grievance >= rules.militancy && self.leverage > 0,
                Code::<Development>::select(
                    self.concedes(),
                    settlement,
                    Code::<Development>::of(Development::Walkout),
                ),
                quiet,
            )
            .bits(),
            Dispute::STRIKE_WORD => Code::<Development>::select(
                collapsed,
                Code::<Development>::of(Development::Collapse),
                Code::<Development>::select(self.concedes(), settlement, quiet),
            )
            .bits(),
            Dispute::AGREEMENT_WORD => {
                Code::<Development>::select(expired || collapsed, expiry, quiet).bits()
            }
            _ => Code::<Development>::select(expired, expiry, quiet).bits(),
        };
        Code::<Development>::load(word)
    }

    fn outcome(
        &self,
        rules: &LaborRules,
        site: &Site,
        standing: &Standing,
        grievance: u32,
    ) -> Standing {
        let mut dispute = standing.dispute;
        let mut wage = standing.wage;
        let mut days = select(
            standing.struck(),
            standing.days + 1,
            max(standing.days, 1) - 1,
        );
        match self.development(rules, site, standing, grievance).bits() {
            Development::WALKOUT => {
                dispute = code_word::<Dispute>(Dispute::Strike);
                days = 0;
                wage = self.ask;
            }
            Development::SETTLEMENT => {
                dispute = code_word::<Dispute>(Dispute::Agreement);
                days = rules.agreement_days;
                wage = self.ask;
            }
            Development::COLLAPSE => {
                dispute = code_word::<Dispute>(Dispute::Defeat);
                days = comptime!(COOLING_DAYS);
                wage = 0;
            }
            Development::EXPIRY => {
                dispute = code_word::<Dispute>(Dispute::Peace);
                days = 0;
                wage = 0;
            }
            _ => {}
        }
        let open = site.firms > 0;
        Standing {
            members: select(open, standing.members, 0),
            dispute: select(open, dispute, code_word::<Dispute>(Dispute::Peace)),
            days: select(open, days, 0),
            wage: select(open, wage, 0),
            fear: select(open, standing.fear, 0),
        }
    }
}

#[system(over = LaterActor)]
pub(crate) fn settle_disputes(
    id: RowId,
    mut firm: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    chapters: Chapters,
    rules: LaborRules,
    roll: Sums<UnionRoll>,
    pickets: Sums<Pickets>,
    anger: Sums<Anger>,
    stamina: Sums<Stamina>,
    mut calls: Post<Calls>,
    mut hunts: Post<Hunts>,
    mut watch: Post<Watch>,
) {
    let row = id.row;
    let profile = profiles.at(Ref::beside(firm.id()));
    if !profile.kind().is_household() {
        let view = firm.view();
        let local = tallied(&profile, &view, &roll, &pickets, &anger, &stamina, row);
        let owner = Owner::of(&config, &rules, profile.owner().row());
        let notoriety = view.notoriety().extract(LOW_WORD);
        let mut roster = Roster::open(&chapters, &rules, &config, &view, row, local);
        let mut struck = 0u32;
        let mut beaten = 0u32;
        let mut hunted_strikers = 0u32;
        let mut hunted_workers = 0u32;
        let mut unwatched = 0u32;
        for place in 0..rules.chapters {
            let site = roster.site(&rules, place);
            let mut standing = Standing::load(&chapters, &rules, row, place);
            standing.members = roster.deal(&chapters, &rules, &config, place);
            let stakes = Stakes::weigh(&config, &view, &rules, &roster, &site, &standing, &owner);
            let recognized = standing.recognized(&rules, &site);
            let next = stakes.outcome(&rules, &site, &standing, local.grievance);
            let exposure = rules.exposure(&config, density(next.members, site.staff), notoriety);
            let prey = owner.ruthless
                && site.firms > 0
                && (next.struck() || recognized)
                && stakes.worth_killing_for(&rules, exposure, site.firms);
            hunt(&chapters, &rules, row, place, select(prey, site.firms, 0));
            next.store(&chapters, &rules, row, place);
            let members = next.members;
            struck += select(next.struck(), members, 0);
            unwatched += select(next.struck() || prey, members, 0);
            hunted_strikers += select(prey && next.struck(), site.firms, 0);
            hunted_workers += select(prey && !next.struck(), site.firms, 0);
            beaten += select(standing.struck() && next.is(Dispute::Defeat), members, 0);
        }
        let fought = Code::<EmployerTactic>::select(
            hunted_strikers + hunted_workers > 0,
            Code::<EmployerTactic>::of(EmployerTactic::Murder),
            Code::<EmployerTactic>::select(
                struck > 0,
                Code::<EmployerTactic>::of(EmployerTactic::Strikebreak),
                Code::<EmployerTactic>::of(EmployerTactic::Bust),
            ),
        );
        let hostile = owner.hostile && local.members > 0;
        firm.set_workforce(ticks(local.staff.workers, 0));
        firm.set_union_members(ticks(local.members, 0));
        firm.set_code(Code::<EmployerTactic>::select(
            hostile,
            fought,
            Code::<EmployerTactic>::of(EmployerTactic::Tolerate),
        ));
        calls.post(row, struck, beaten);
        hunts.post(row, hunted_strikers, hunted_workers);
        watch.post(row, select(hostile, local.members - unwatched, 0), 0u32);
    }
}

pub(crate) struct Hangings;

impl Tally for Hangings {
    type By = Actor;
}

#[system(over = LaterActor)]
pub(crate) fn hold_inquests(
    id: RowId,
    mut firm: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    chapters: Chapters,
    rules: LaborRules,
    hunts: Sums<Hunts>,
    toll: Sums<Toll>,
    dues: Sums<Dues>,
    strike_pay: Sums<StrikePay>,
    mut verdicts: Post<Verdicts>,
    mut compensations: Post<Compensation>,
    mut hangings: Post<Hangings>,
) {
    let row = id.row;
    let profile = profiles.at(Ref::beside(firm.id()));
    if !profile.kind().is_household() {
        let tolerant = firm.code::<EmployerTactic>().is(EmployerTactic::Tolerate);
        let raised = plus(firm.strike_fund(), dues.amount(row)).value;
        let fund = minus(raised, strike_pay.amount(row));
        let union = firm.union_members().extract(LOW_WORD);
        let seized = select(union == 0, fund, zero());
        let cash = plus(firm.cash(), seized).value;
        firm.set_strike_fund(minus(fund, seized));
        let notoriety = firm.notoriety().extract(LOW_WORD);
        let workforce = firm.workforce().extract(LOW_WORD);
        let wage = firm.wage().extract(LOW_WORD);
        let firms = profile.firms();
        let view = firm.view();
        let mut strikers = toll.first(row);
        let mut workers = toll.second(row);
        let victims = strikers + workers;
        let mut struck_hunts = hunts.first(row);
        let mut other_hunts = hunts.second(row);
        let mut struck_down = 0u32;
        let mut solved = 0u32;
        let staff = Staff::of(&profile, &view, workforce);
        let mut muster = Muster::none();
        for place in 0..rules.chapters {
            let site = Site::of(&rules, firm.id().row(), &staff, firms, place);
            let mut standing = Standing::load(&chapters, &rules, row, place);
            let pressure = select(tolerant, 0, comptime!(PRESSURE));
            let calmer = (standing.fear * (PRESSURE_MEMORY - 1) + pressure) / PRESSURE_MEMORY;
            if hunted(&chapters, &rules, row, place) > 0 {
                let struck = standing.struck();
                let among = select(struck, strikers, workers);
                let hunting = select(struck, struck_hunts, other_hunts);
                let lost = turnout(
                    rules.draw(&config, site.draw_key, Chance::Killing),
                    among,
                    site.firms,
                    hunting,
                );
                strikers -= select(struck, lost, 0);
                workers -= select(struck, 0, lost);
                struck_hunts -= select(struck, site.firms, 0);
                other_hunts -= select(struck, 0, site.firms);
                let shocked = min(lost, site.firms);
                let exposure =
                    rules.exposure(&config, density(standing.members, site.staff), notoriety);
                let caught = rules.turnout(
                    &config,
                    site.draw_key,
                    shocked,
                    exposure * (MILLION / POLICY_SCALE),
                    Chance::Inquest,
                );
                struck_down += shocked;
                solved += caught;
                let shaken = min(
                    standing.fear + fraction(comptime!(TERROR), shocked - caught, site.firms),
                    POLICY_SCALE,
                );
                let relieved = shaken - portion(shaken, caught, site.firms);
                standing.fear = select(shocked > 0, relieved, calmer);
                if caught > 0 {
                    standing.wage = standing.demand(&view, &rules);
                    standing.dispute = code_word::<Dispute>(Dispute::Agreement);
                    standing.days = term(rules.agreement_days, caught, site.firms);
                }
                standing.members -= min(lost, standing.members);
                hunt(&chapters, &rules, row, place, 0u32);
            } else {
                standing.fear = calmer;
            }
            standing.store(&chapters, &rules, row, place);
            muster.count(&site, &standing);
        }
        let verdict = Code::<Verdict>::select(
            victims == 0,
            Code::<Verdict>::of(Verdict::Nobody),
            Code::<Verdict>::select(
                solved > 0,
                Code::<Verdict>::of(Verdict::Hanged),
                Code::<Verdict>::of(Verdict::Unsolved),
            ),
        );
        match verdict.bits() {
            Verdict::NOBODY => {
                firm.set_notoriety(ticks(max(notoriety, RUMOR_FADES) - RUMOR_FADES, 0));
            }
            _ => {
                let unsolved = struck_down - solved;
                let rumor = min(
                    notoriety + fraction(comptime!(RUMOR), unsolved, firms),
                    POLICY_SCALE,
                );
                firm.set_notoriety(ticks(
                    rumor + portion(POLICY_SCALE - rumor, solved, firms),
                    0,
                ));
            }
        }
        let mut compensation = zero();
        if verdict.is(Verdict::Hanged) {
            let pay = wage * shift_minutes(&config, &firm.view());
            compensation = minimum(
                times32(pay, portion(rules.compensation_days, solved, struck_down)),
                divide(cash, max(victims, 1)),
            );
            firm.set_code(Code::<EmployerTactic>::of(EmployerTactic::Tolerate));
            hangings.post(profile.owner().row(), 1u32, 0u32);
        }
        let agreed = firm.agreed_firms().extract(LOW_WORD);
        let renegotiated = muster.agreed_firms != agreed || solved > 0;
        let held = select(
            renegotiated,
            muster.wage_floor(wage, firms),
            firm.agreed_wage().extract(LOW_WORD),
        );
        firm.set_agreed_wage(ticks(
            select(muster.agreed_firms > 0, held, muster.asked()),
            0,
        ));
        firm.set_intimidation(ticks(muster.fear(firms), 0));
        firm.set_code(muster.dispute());
        firm.set_dispute_days(ticks(muster.days(), 0));
        firm.set_struck_firms(ticks(muster.struck_firms, 0));
        firm.set_struck_members(ticks(muster.struck_members, 0));
        firm.set_agreed_firms(ticks(muster.agreed_firms, 0));
        firm.set_beaten_firms(ticks(muster.beaten_firms(), 0));
        firm.set_union_clustering(ticks(muster.clustering(union, workforce), 0));
        firm.set_cash(minus(cash, times(compensation, victims).value));
        verdicts.post(
            row,
            verdict.bits(),
            fraction(comptime!(OUTRAGE), solved, firms),
        );
        compensations.post(
            row,
            compensation.extract(LOW_WORD),
            compensation.extract(HIGH_WORD),
        );
    }
}
