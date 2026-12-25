use crate::{
    rules::{Chance, LaborRules, MILLION},
    strongholds::{Quorum, Strongholds},
    workers::{Anger, Dues, Pickets, Stamina, StrikePay, Toll, UnionRoll, density, portion},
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

impl Tally for Verdicts {
    type By = LaterActor;
}

impl Tally for Compensation {
    type By = LaterActor;
}

#[derive(CubeType, Clone, Copy)]
pub(crate) struct Local {
    pub firms: u32,
    pub workforce: u32,
    pub members: u32,
    pub pickets: u32,
    pub grievance: u32,
    pub endurance: u32,
}

#[cube]
fn fraction(amount: u32, part: u32, whole: u32) -> u32 {
    u32::cast_from(quotient_up(
        u64::cast_from(amount) * u64::cast_from(part),
        u64::cast_from(whole),
    ))
}

#[cube]
impl Local {
    fn tallied(
        firms: u32,
        roll: &Sums<UnionRoll>,
        pickets: &Sums<Pickets>,
        anger: &Sums<Anger>,
        stamina: &Sums<Stamina>,
        row: u32,
    ) -> Self {
        let members = roll.second(row);
        Local {
            firms,
            workforce: roll.first(row),
            members,
            pickets: pickets.first(row),
            grievance: divide(anger.amount(row), max(members, 1)).extract(LOW_WORD),
            endurance: divide(stamina.amount(row), max(members, 1)).extract(LOW_WORD),
        }
    }

    fn part(&self, amount: u32, strong: &Strongholds) -> u32 {
        portion(amount, strong.firms, self.firms)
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
        strong: &Strongholds,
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
            local.part(firm.plan().extract(LOW_WORD), strong),
        );
        let expected = select(owner.hostile, elapsed, max(elapsed, local.endurance));
        let leverage = min(missing, strong.members);
        let payroll = u64::cast_from(ask)
            * u64::cast_from(shift_minutes(config, firm))
            * u64::cast_from(local.workforce);
        Stakes {
            ask,
            leverage,
            concession: u64::cast_from(raise * rules.agreement_days)
                * u64::cast_from(local.part(local.workforce, strong)),
            holdout: u64::cast_from(leverage * POLICY_SCALE) * u64::cast_from(expected),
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
}

#[derive(CubeType, Clone, Copy)]
struct Standoff {
    local: Local,
    quorum: Quorum,
    strong: Strongholds,
    stakes: Stakes,
    owner: Owner,
}

#[cube]
impl Standoff {
    fn of(
        config: &EconomyConfig,
        firm: &ActorView,
        rules: &LaborRules,
        local: Local,
        owner: Owner,
    ) -> Self {
        let quorum = Quorum::of(firm, &local, rules);
        let strong = Strongholds::today(config, firm, rules, &local, &quorum);
        let stakes = Stakes::weigh(config, firm, rules, &local, &strong, &owner);
        Standoff {
            local,
            quorum,
            strong,
            stakes,
            owner,
        }
    }

    fn development(&self, firm: &ActorView, rules: &LaborRules) -> Code<Development> {
        let quiet = Code::<Development>::of(Development::Quiet);
        let expiry = Code::<Development>::of(Development::Expiry);
        let settlement = Code::<Development>::of(Development::Settlement);
        let expired = firm.dispute_days().extract(LOW_WORD) == 0;
        let collapsed = self.strong.firms == 0;
        let word = match firm.code::<Dispute>().bits() {
            Dispute::PEACE_WORD => Code::<Development>::select(
                !collapsed && self.local.grievance >= rules.militancy && self.stakes.leverage > 0,
                Code::<Development>::select(
                    self.stakes.concedes(),
                    settlement,
                    Code::<Development>::of(Development::Walkout),
                ),
                quiet,
            )
            .bits(),
            Dispute::STRIKE_WORD => Code::<Development>::select(
                collapsed,
                Code::<Development>::of(Development::Collapse),
                Code::<Development>::select(self.stakes.concedes(), settlement, quiet),
            )
            .bits(),
            Dispute::AGREEMENT_WORD => {
                Code::<Development>::select(expired || collapsed, expiry, quiet).bits()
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
    ) -> Code<EmployerTactic> {
        let strong = &self.strong;
        let struck = Workplace::of(firm).struck();
        let exposure = rules.exposure(
            config,
            density(
                strong.members,
                self.local.part(self.local.workforce, strong),
            ),
            firm.notoriety().extract(LOW_WORD),
        );
        let recognized = strong.firms > 0 && strong.members / self.quorum.gather >= strong.firms;
        let murderous = self.owner.ruthless
            && (struck || recognized)
            && self.stakes.worth_killing_for(rules, exposure, strong.firms);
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
            self.owner.hostile && self.local.members > 0,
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
    pickets: Sums<Pickets>,
    anger: Sums<Anger>,
    stamina: Sums<Stamina>,
) {
    let profile = profiles.at(Ref::beside(firm.id()));
    if !profile.kind().is_household() {
        let local = Local::tallied(profile.firms(), &roll, &pickets, &anger, &stamina, id.row);
        let owner = Owner::of(&config, &rules, profile.owner().row());
        let standoff = Standoff::of(&config, &firm.view(), &rules, local, owner);
        let strong = &standoff.strong;
        let local = &standoff.local;
        let ask = standoff.stakes.ask;
        let beaten = firm.organized_firms().extract(LOW_WORD);
        firm.set_workforce(ticks(local.workforce, 0));
        firm.set_union_members(ticks(local.members, 0));
        firm.set_organized_firms(ticks(strong.firms, 0));
        firm.set_organized_members(ticks(strong.members, 0));
        match standoff.development(&firm.view(), &rules).bits() {
            Development::WALKOUT => Terms {
                dispute: Code::<Dispute>::of(Dispute::Strike),
                days: 0,
                wage: ask,
            }
            .sign(&mut firm),
            Development::SETTLEMENT => Terms {
                dispute: Code::<Dispute>::of(Dispute::Agreement),
                days: term(rules.agreement_days, strong.firms, local.firms),
                wage: ask,
            }
            .sign(&mut firm),
            Development::COLLAPSE => Terms {
                dispute: Code::<Dispute>::of(Dispute::Defeat),
                days: term(comptime!(COOLING_DAYS), beaten, local.firms),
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
        let tactic = standoff.tactic(&config, &firm.view(), &rules);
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
    dues: Sums<Dues>,
    strike_pay: Sums<StrikePay>,
    mut verdicts: Post<Verdicts>,
    mut compensations: Post<Compensation>,
    mut hangings: Post<Hangings>,
) {
    let row = id.row;
    let profile = profiles.at(Ref::beside(firm.id()));
    if !profile.kind().is_household() {
        let victims = toll.first(row);
        let place = Workplace::of(&firm.view());
        let raised = plus(firm.strike_fund(), dues.amount(row)).value;
        let fund = minus(raised, strike_pay.amount(row));
        let union = firm.union_members().extract(LOW_WORD);
        let seized = select(union == 0, fund, zero());
        let cash = plus(firm.cash(), seized).value;
        firm.set_strike_fund(minus(fund, seized));
        let notoriety = firm.notoriety().extract(LOW_WORD);
        let intimidation = firm.intimidation().extract(LOW_WORD);
        let firms = profile.firms();
        let organized = firm.organized_members().extract(LOW_WORD);
        let exposure = rules.exposure(
            &config,
            density(
                organized,
                portion(firm.workforce().extract(LOW_WORD), place.organized, firms),
            ),
            notoriety,
        );
        let struck_down = min(victims, place.organized);
        let solved = rules.turnout(
            &config,
            firm.id().row(),
            struck_down,
            exposure * (MILLION / POLICY_SCALE),
            Chance::Inquest,
        );
        let verdict = Code::<Verdict>::select(
            victims == 0,
            Code::<Verdict>::of(Verdict::Nobody),
            Code::<Verdict>::select(
                solved > 0,
                Code::<Verdict>::of(Verdict::Hanged),
                Code::<Verdict>::of(Verdict::Unsolved),
            ),
        );
        firm.set_organized_members(ticks(organized - min(victims, organized), 0));
        match verdict.bits() {
            Verdict::NOBODY => {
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
            _ => {
                let unsolved = struck_down - solved;
                let fear = min(
                    intimidation + fraction(comptime!(TERROR), unsolved, firms),
                    POLICY_SCALE,
                );
                let rumor = min(
                    notoriety + fraction(comptime!(RUMOR), unsolved, firms),
                    POLICY_SCALE,
                );
                firm.set_intimidation(ticks(fear - portion(fear, solved, firms), 0));
                firm.set_notoriety(ticks(
                    rumor + portion(POLICY_SCALE - rumor, solved, firms),
                    0,
                ));
            }
        }
        let mut compensation = zero();
        if verdict.is(Verdict::Hanged) {
            let pay = firm.wage().extract(LOW_WORD) * shift_minutes(&config, &firm.view());
            compensation = minimum(
                times32(pay, portion(rules.compensation_days, solved, struck_down)),
                divide(cash, max(victims, 1)),
            );
            let terms = Terms {
                dispute: Code::<Dispute>::of(Dispute::Agreement),
                days: term(rules.agreement_days, solved, firms),
                wage: demanded_wage(&firm.view(), &rules),
            };
            terms.sign(&mut firm);
            firm.set_code(Code::<EmployerTactic>::of(EmployerTactic::Tolerate));
            hangings.post(profile.owner().row(), 1u32, 0u32);
        }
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
