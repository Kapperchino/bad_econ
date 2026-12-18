use crate::{
    rules::{Chance, LaborRules, MILLION},
    workers::density,
};
use bad_econ_compute::parallel::scatter::ScatterSlots;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{
    codes::word_codes,
    labor::{Dispute, EmployerTactic},
};
use bad_econ_world::{firms::shift_minutes, host::Books, tables::actor, *};
use burn_wgpu::CubeTensor;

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

#[derive(CubeType, CubeLaunch)]
pub(crate) struct Verdicts {
    words: Words,
}

impl Verdicts {
    pub const WORDS: usize = 1 + TICK_WORDS;
}

impl VerdictsLaunch {
    pub fn over(words: &CubeTensor) -> Self {
        Self::new(words.buffer_arg())
    }
}

#[cube]
impl Verdicts {
    pub fn verdict(&self, row: u32) -> Code<Verdict> {
        Code::<Verdict>::load(self.words.get(row * comptime!(Verdicts::WORDS as u32)))
    }

    pub fn compensation(&self, row: u32) -> Ticks {
        self.words
            .amount(row * comptime!(Verdicts::WORDS as u32) + 1)
    }

    fn pronounce(&mut self, row: u32, verdict: Code<Verdict>, compensation: Ticks) {
        let base = row * comptime!(Verdicts::WORDS as u32);
        self.words.set(base, verdict.bits());
        self.words.set_amount(base + 1, compensation);
    }
}

#[derive(CubeType, Clone, Copy)]
struct Local {
    firm: u32,
    workforce: u32,
    members: u32,
    density: u32,
    grievance: u32,
    endurance: u32,
}

#[cube]
impl Local {
    fn tallied(input: &DisputeInput, firm: u32, row: u32) -> Self {
        let workforce = input.roll.get(2 * row);
        let members = input.roll.get(2 * row + 1);
        Local {
            firm,
            workforce,
            members,
            density: density(members, workforce),
            grievance: input.mood.get(2 * row) / max(members, 1),
            endurance: input.mood.get(2 * row + 1) / max(members, 1),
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
fn demanded_wage(ledger: &Ledger<'_>, rules: &LaborRules, firm: u32) -> u32 {
    let wage = ledger.number(Field::Wage, firm);
    select(
        Workplace::at(ledger, firm).struck(),
        ledger.number(Field::AgreedWage, firm),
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
    fn weigh(ledger: &Ledger<'_>, rules: &LaborRules, local: &Local, owner: &Owner) -> Self {
        let firm = local.firm;
        let wage = max(ledger.number(Field::Wage, firm), 1);
        let ask = demanded_wage(ledger, rules, firm);
        let raise = (max(ask, wage) - wage) * POLICY_SCALE / wage;
        let struck = Workplace::at(ledger, firm).struck();
        let elapsed = select(struck, ledger.number(Field::DisputeDays, firm), 0);
        let missing = select(
            struck,
            ledger.number(Field::Slots, firm),
            ledger.number(Field::Plan, firm),
        );
        let expected = select(owner.hostile, elapsed, max(elapsed, local.endurance));
        let leverage = min(missing, local.members);
        let payroll = u64::cast_from(ask)
            * u64::cast_from(shift_minutes(ledger, firm))
            * u64::cast_from(local.workforce);
        Stakes {
            ask,
            leverage,
            concession: u64::cast_from(raise * rules.agreement_days)
                * u64::cast_from(local.workforce),
            holdout: u64::cast_from(leverage * POLICY_SCALE) * u64::cast_from(expected),
            affordable: native(ledger.value(Field::Cash, firm)) >= payroll,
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
        ledger: &Ledger<'_>,
        rules: &LaborRules,
        stakes: &Stakes,
    ) -> Code<Development> {
        let quiet = Code::<Development>::of(Development::Quiet);
        let expiry = Code::<Development>::of(Development::Expiry);
        let settlement = Code::<Development>::of(Development::Settlement);
        let expired = ledger.number(Field::DisputeDays, self.firm) == 0;
        let word = match ledger.code::<Dispute>(self.firm).bits() {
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
        ledger: &Ledger<'_>,
        rules: &LaborRules,
        stakes: &Stakes,
        owner: &Owner,
    ) -> Code<EmployerTactic> {
        let struck = Workplace::at(ledger, self.firm).struck();
        let exposure = rules.exposure(
            ledger.config,
            self.density,
            ledger.number(Field::Notoriety, self.firm),
        );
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
    fn sign(&self, ledger: &mut Ledger<'_>, firm: u32) {
        ledger.set_code(firm, self.dispute);
        ledger.set_number(Field::DisputeDays, firm, self.days);
        ledger.set_number(Field::AgreedWage, firm, self.wage);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct DisputeInput {
    pub rules: LaborRules,
    pub roll: Words,
    pub mood: Words,
}

#[system(threads)]
#[access(
    reads(
        Actor::cash,
        Actor::labor_minutes,
        Actor::notoriety,
        Actor::opening_minutes,
        Actor::plan,
        Actor::slots,
        Actor::wage
    ),
    writes(
        Actor::agreed_wage,
        Actor::dispute,
        Actor::dispute_days,
        Actor::employer_tactic,
        Actor::union_members,
        Actor::workforce
    )
)]
pub(crate) fn settle_disputes(books: Books, input: Config<DisputeInput>, members: Members) {
    let config = &books.config;
    let firm = config.first_firm + members.item;
    if firm < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let rules = input.value.rules;
        let local = Local::tallied(&input.value, firm, members.item);
        let owner = Owner::of(config, &rules, books.actors.owner(firm));
        let stakes = Stakes::weigh(&ledger, &rules, &local, &owner);
        ledger.set_number(Field::Workforce, firm, local.workforce);
        ledger.set_number(Field::UnionMembers, firm, local.members);
        match local.development(&ledger, &rules, &stakes).bits() {
            Development::WALKOUT => Terms {
                dispute: Code::<Dispute>::of(Dispute::Strike),
                days: 0,
                wage: stakes.ask,
            }
            .sign(&mut ledger, firm),
            Development::SETTLEMENT => Terms {
                dispute: Code::<Dispute>::of(Dispute::Agreement),
                days: rules.agreement_days,
                wage: stakes.ask,
            }
            .sign(&mut ledger, firm),
            Development::COLLAPSE => Terms {
                dispute: Code::<Dispute>::of(Dispute::Defeat),
                days: comptime!(COOLING_DAYS),
                wage: 0,
            }
            .sign(&mut ledger, firm),
            Development::EXPIRY => Terms {
                dispute: Code::<Dispute>::of(Dispute::Peace),
                days: 0,
                wage: 0,
            }
            .sign(&mut ledger, firm),
            _ => {
                let days = ledger.number(Field::DisputeDays, firm);
                let struck = Workplace::at(&ledger, firm).struck();
                ledger.set_number(
                    Field::DisputeDays,
                    firm,
                    select(struck, days + 1, max(days, 1) - 1),
                );
            }
        }
        let tactic = local.tactic(&ledger, &rules, &stakes, &owner);
        ledger.set_code(firm, tactic);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct InquestInput {
    pub rules: LaborRules,
    pub toll: Words,
    pub verdicts: Verdicts,
    pub hangings: Words,
    pub firms: u32,
}

#[system(threads)]
#[access(
    reads(
        Actor::labor_minutes,
        Actor::opening_minutes,
        Actor::union_members,
        Actor::wage,
        Actor::workforce
    ),
    writes(
        Actor::agreed_wage,
        Actor::cash,
        Actor::dispute,
        Actor::dispute_days,
        Actor::employer_tactic,
        Actor::intimidation,
        Actor::notoriety,
        Actor::strike_fund
    )
)]
pub(crate) fn hold_inquests(books: Books, mut input: Config<InquestInput>, members: Members) {
    let config = &books.config;
    let row = members.item;
    let firm = config.first_firm + row;
    if firm < config.actors {
        let mut ledger = Ledger::new(&books.words, config);
        let rules = input.value.rules;
        let victims = input.value.toll.get(2 * row);
        let moved = ticks(input.value.toll.get(2 * row + 1), 0);
        let workplace = Workplace::at(&ledger, firm);
        let held = ledger.value(Field::StrikeFund, firm);
        let fund = select(
            workplace.struck(),
            minus(held, moved),
            plus(held, moved).value,
        );
        let union = ledger.number(Field::UnionMembers, firm);
        let seized = select(union == 0, fund, zero());
        let cash = plus(ledger.value(Field::Cash, firm), seized).value;
        ledger.set(Field::StrikeFund, firm, minus(fund, seized));
        let notoriety = ledger.number(Field::Notoriety, firm);
        let intimidation = ledger.number(Field::Intimidation, firm);
        let exposure = rules.exposure(
            config,
            density(union, ledger.number(Field::Workforce, firm)),
            notoriety,
        );
        let solved = rules.happens(
            config,
            firm,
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
                let pay = ledger.number(Field::Wage, firm) * shift_minutes(&ledger, firm);
                compensation = minimum(
                    times32(pay, rules.compensation_days),
                    divide(cash, max(victims, 1)),
                );
                let terms = Terms {
                    dispute: Code::<Dispute>::of(Dispute::Agreement),
                    days: rules.agreement_days,
                    wage: demanded_wage(&ledger, &rules, firm),
                };
                terms.sign(&mut ledger, firm);
                ledger.set_code(firm, Code::<EmployerTactic>::of(EmployerTactic::Tolerate));
                ledger.set_number(Field::Intimidation, firm, 0);
                ledger.set_number(Field::Notoriety, firm, POLICY_SCALE);
            }
            Verdict::UNSOLVED => {
                ledger.set_number(
                    Field::Intimidation,
                    firm,
                    min(intimidation + TERROR, POLICY_SCALE),
                );
                ledger.set_number(Field::Notoriety, firm, min(notoriety + RUMOR, POLICY_SCALE));
            }
            _ => {
                let pressure = select(
                    workplace.tactic.is(EmployerTactic::Tolerate),
                    0,
                    comptime!(PRESSURE),
                );
                ledger.set_number(
                    Field::Intimidation,
                    firm,
                    (intimidation * (PRESSURE_MEMORY - 1) + pressure) / PRESSURE_MEMORY,
                );
                ledger.set_number(
                    Field::Notoriety,
                    firm,
                    max(notoriety, RUMOR_FADES) - RUMOR_FADES,
                );
            }
        }
        ledger.set(
            Field::Cash,
            firm,
            minus(cash, times(compensation, victims).value),
        );
        input.value.verdicts.pronounce(row, verdict, compensation);
        let slots = ScatterSlots::new(input.value.firms);
        if verdict.is(Verdict::Hanged) {
            slots.store(
                &mut input.value.hangings,
                row,
                books.actors.owner(firm),
                1u32,
                0u32,
            );
        } else {
            slots.clear(&mut input.value.hangings, row);
        }
    }
}
