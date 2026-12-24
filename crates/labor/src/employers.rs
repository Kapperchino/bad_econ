use crate::{
    rules::{Chance, LaborRules, MILLION},
    workers::{Anger, Contributions, Stamina, Toll, UnionRoll, density},
};
use bad_econ_core::{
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
    labor::Workplace,
    tables::{Actor, ActorRow, ActorView, LaterActor},
    *,
};

const COOLING_DAYS: u32 = 30;
const GALLOWS_DAYS: u32 = 3650;
const TERROR: u32 = 300;
const RUMOR: u32 = 200;
const RUMOR_FADES: u32 = 2;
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
        Nobody = 0,
        Unsolved = 1 => UNSOLVED,
        Hanged = 2 => HANGED,
    }
}

pub(crate) struct Verdicts;
pub(crate) struct Compensation;

impl Tally for Verdicts {
    type By = LaterActor;
}

impl Tally for Compensation {
    type By = LaterActor;
}

#[derive(CubeType, Clone, Copy)]
struct Local {
    workforce: u32,
    members: u32,
    density: u32,
    grievance: u32,
    endurance: u32,
}

#[cube]
impl Local {
    fn tallied(
        roll: &Sums<UnionRoll>,
        anger: &Sums<Anger>,
        stamina: &Sums<Stamina>,
        row: u32,
    ) -> Self {
        let workforce = roll.first(row);
        let members = roll.second(row);
        Local {
            workforce,
            members,
            density: density(members, workforce),
            grievance: divide(anger.amount(row), max(members, 1)).extract(LOW_WORD),
            endurance: divide(stamina.amount(row), max(members, 1)).extract(LOW_WORD),
        }
    }

    fn recognized(&self, rules: &LaborRules) -> bool {
        self.density >= rules.recognition
    }

    fn collapsed(&self, rules: &LaborRules) -> bool {
        2 * self.density < rules.recognition
    }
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

#[cube]
fn demanded_wage(firm: &ActorView, rules: &LaborRules) -> u32 {
    let wage = firm.wage().extract(LOW_WORD);
    select(
        Workplace::of(firm).struck(),
        firm.agreed_wage().extract(LOW_WORD),
        min(
            wage + max(wage * rules.demand / POLICY_SCALE, 1),
            MAXIMUM_WAGE,
        ),
    )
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
        local: &Local,
        owner: &Owner,
    ) -> Self {
        let wage = max(firm.wage().extract(LOW_WORD), 1);
        let ask = demanded_wage(firm, rules);
        let raise = (max(ask, wage) - wage) * POLICY_SCALE / wage;
        let struck = Workplace::of(firm).struck();
        let elapsed = select(struck, firm.dispute_days().extract(LOW_WORD), 0);
        let missing = select(
            struck,
            firm.slots().extract(LOW_WORD),
            firm.plan().extract(LOW_WORD),
        );
        let expected = select(owner.hostile, elapsed, max(elapsed, local.endurance));
        let leverage = min(missing, local.members);
        let payroll = u64::cast_from(ask)
            * u64::cast_from(shift_minutes(config, firm))
            * u64::cast_from(local.workforce);
        Stakes {
            ask,
            leverage,
            concession: u64::cast_from(raise * rules.agreement_days)
                * u64::cast_from(local.workforce),
            holdout: u64::cast_from(leverage * POLICY_SCALE) * u64::cast_from(expected),
            affordable: native(firm.cash()) >= payroll,
        }
    }

    fn concedes(&self) -> bool {
        self.affordable && self.concession <= self.holdout
    }

    fn worth_killing_for(&self, rules: &LaborRules, exposure: u32) -> bool {
        let penalty = u64::cast_from(comptime!(GALLOWS_DAYS) + rules.compensation_days)
            * u64::cast_from(POLICY_SCALE);
        self.concession * u64::cast_from(POLICY_SCALE - exposure)
            > penalty * u64::cast_from(exposure)
    }
}

#[cube]
impl Local {
    fn development(
        &self,
        firm: &ActorView,
        rules: &LaborRules,
        stakes: &Stakes,
    ) -> Code<Development> {
        let quiet = Code::<Development>::of(Development::Quiet);
        let expiry = Code::<Development>::of(Development::Expiry);
        let settlement = Code::<Development>::of(Development::Settlement);
        let expired = firm.dispute_days().extract(LOW_WORD) == 0;
        let word = match firm.code::<Dispute>().bits() {
            Dispute::PEACE_WORD => Code::<Development>::select(
                self.recognized(rules) && self.grievance >= rules.militancy && stakes.leverage > 0,
                Code::<Development>::select(
                    stakes.concedes(),
                    settlement,
                    Code::<Development>::of(Development::Walkout),
                ),
                quiet,
            )
            .bits(),
            Dispute::STRIKE_WORD => Code::<Development>::select(
                self.collapsed(rules),
                Code::<Development>::of(Development::Collapse),
                Code::<Development>::select(stakes.concedes(), settlement, quiet),
            )
            .bits(),
            Dispute::AGREEMENT_WORD => {
                Code::<Development>::select(expired || self.collapsed(rules), expiry, quiet).bits()
            }
            _ => Code::<Development>::select(expired, expiry, quiet).bits(),
        };
        Code::<Development>::load(word)
    }

    fn tactic(
        &self,
        config: &EconomyConfig,
        firm: &ActorView,
        rules: &LaborRules,
        stakes: &Stakes,
        owner: &Owner,
    ) -> Code<EmployerTactic> {
        let struck = Workplace::of(firm).struck();
        let exposure = rules.exposure(config, self.density, firm.notoriety().extract(LOW_WORD));
        let murderous = owner.ruthless
            && (struck || self.recognized(rules))
            && stakes.worth_killing_for(rules, exposure);
        let fought = Code::<EmployerTactic>::select(
            murderous,
            Code::<EmployerTactic>::of(EmployerTactic::Murder),
            Code::<EmployerTactic>::select(
                struck,
                Code::<EmployerTactic>::of(EmployerTactic::Strikebreak),
                Code::<EmployerTactic>::of(EmployerTactic::Bust),
            ),
        );
        Code::<EmployerTactic>::select(
            owner.hostile && self.members > 0,
            fought,
            Code::<EmployerTactic>::of(EmployerTactic::Tolerate),
        )
    }
}

#[derive(CubeType, Clone, Copy)]
struct Terms {
    dispute: Code<Dispute>,
    days: u32,
    wage: u32,
}

#[cube]
impl Terms {
    fn sign(&self, firm: &mut ActorRow) {
        firm.set_code(self.dispute);
        firm.set_dispute_days(ticks(self.days, 0));
        firm.set_agreed_wage(ticks(self.wage, 0));
    }
}

#[system(over = LaterActor)]
pub(crate) fn settle_disputes(
    id: RowId,
    mut firm: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    rules: LaborRules,
    roll: Sums<UnionRoll>,
    anger: Sums<Anger>,
    stamina: Sums<Stamina>,
) {
    let profile = profiles.at(Ref::beside(firm.id()));
    if !profile.kind().is_household() {
        let local = Local::tallied(&roll, &anger, &stamina, id.row);
        let owner = Owner::of(&config, &rules, profile.owner().row());
        let stakes = Stakes::weigh(&config, &firm.view(), &rules, &local, &owner);
        firm.set_workforce(ticks(local.workforce, 0));
        firm.set_union_members(ticks(local.members, 0));
        match local.development(&firm.view(), &rules, &stakes).bits() {
            Development::WALKOUT => Terms {
                dispute: Code::<Dispute>::of(Dispute::Strike),
                days: 0,
                wage: stakes.ask,
            }
            .sign(&mut firm),
            Development::SETTLEMENT => Terms {
                dispute: Code::<Dispute>::of(Dispute::Agreement),
                days: rules.agreement_days,
                wage: stakes.ask,
            }
            .sign(&mut firm),
            Development::COLLAPSE => Terms {
                dispute: Code::<Dispute>::of(Dispute::Defeat),
                days: comptime!(COOLING_DAYS),
                wage: 0,
            }
            .sign(&mut firm),
            Development::EXPIRY => Terms {
                dispute: Code::<Dispute>::of(Dispute::Peace),
                days: 0,
                wage: 0,
            }
            .sign(&mut firm),
            _ => {
                let days = firm.dispute_days().extract(LOW_WORD);
                let struck = Workplace::of(&firm.view()).struck();
                firm.set_dispute_days(ticks(select(struck, days + 1, max(days, 1) - 1), 0));
            }
        }
        let tactic = local.tactic(&config, &firm.view(), &rules, &stakes, &owner);
        firm.set_code(tactic);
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
    rules: LaborRules,
    toll: Sums<Toll>,
    contributions: Sums<Contributions>,
    mut verdicts: Post<Verdicts>,
    mut compensations: Post<Compensation>,
    mut hangings: Post<Hangings>,
) {
    let row = id.row;
    let profile = profiles.at(Ref::beside(firm.id()));
    if !profile.kind().is_household() {
        let victims = toll.first(row);
        let moved = contributions.amount(row);
        let place = Workplace::of(&firm.view());
        let held = firm.strike_fund();
        let fund = select(place.struck(), minus(held, moved), plus(held, moved).value);
        let union = firm.union_members().extract(LOW_WORD);
        let seized = select(union == 0, fund, zero());
        let cash = plus(firm.cash(), seized).value;
        firm.set_strike_fund(minus(fund, seized));
        let notoriety = firm.notoriety().extract(LOW_WORD);
        let intimidation = firm.intimidation().extract(LOW_WORD);
        let exposure = rules.exposure(
            &config,
            density(union, firm.workforce().extract(LOW_WORD)),
            notoriety,
        );
        let solved = rules.happens(
            &config,
            firm.id().row(),
            exposure * (MILLION / POLICY_SCALE),
            Chance::Inquest,
        );
        let verdict = Code::<Verdict>::select(
            victims == 0,
            Code::<Verdict>::of(Verdict::Nobody),
            Code::<Verdict>::select(
                solved,
                Code::<Verdict>::of(Verdict::Hanged),
                Code::<Verdict>::of(Verdict::Unsolved),
            ),
        );
        let mut compensation = zero();
        match verdict.bits() {
            Verdict::HANGED => {
                let pay = firm.wage().extract(LOW_WORD) * shift_minutes(&config, &firm.view());
                compensation = minimum(
                    times32(pay, rules.compensation_days),
                    divide(cash, max(victims, 1)),
                );
                let terms = Terms {
                    dispute: Code::<Dispute>::of(Dispute::Agreement),
                    days: rules.agreement_days,
                    wage: demanded_wage(&firm.view(), &rules),
                };
                terms.sign(&mut firm);
                firm.set_code(Code::<EmployerTactic>::of(EmployerTactic::Tolerate));
                firm.set_intimidation(ticks(0, 0));
                firm.set_notoriety(ticks(POLICY_SCALE, 0));
            }
            Verdict::UNSOLVED => {
                firm.set_intimidation(ticks(min(intimidation + TERROR, POLICY_SCALE), 0));
                firm.set_notoriety(ticks(min(notoriety + RUMOR, POLICY_SCALE), 0));
            }
            _ => {
                let pressure = select(
                    place.tactic.is(EmployerTactic::Tolerate),
                    0,
                    comptime!(PRESSURE),
                );
                firm.set_intimidation(ticks(
                    (intimidation * (PRESSURE_MEMORY - 1) + pressure) / PRESSURE_MEMORY,
                    0,
                ));
                firm.set_notoriety(ticks(max(notoriety, RUMOR_FADES) - RUMOR_FADES, 0));
            }
        }
        firm.set_cash(minus(cash, times(compensation, victims).value));
        verdicts.post(row, verdict.bits(), 0u32);
        compensations.post(
            row,
            compensation.extract(LOW_WORD),
            compensation.extract(HIGH_WORD),
        );
        if verdict.is(Verdict::Hanged) {
            hangings.post(profile.owner().row(), 1u32, 0u32);
        }
    }
}
