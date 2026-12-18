use crate::{
    employers::{Verdict, Verdicts},
    rules::{Chance, LaborRules, MILLION, below},
};
use bad_econ_agents::{
    households::{food::HouseholdRation, team},
    public::earner::Earner,
};
use bad_econ_compute::parallel::scatter::ScatterSlots;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::labor::{Dispute, EmployerTactic, UnionStanding};
use bad_econ_world::{
    firms::shift_minutes,
    host::{Books, Control},
    tables::actor,
    *,
};

const LONGEST_HOLDOUT: u32 = 60;
const SAVINGS_DAYS: u32 = 7;
const STRIKE_TERM: u32 = 2;
const OUTRAGE: u32 = 300;
const GRIEVANCE_MEMORY: u32 = 7;
const LIVING_COST: u32 = 1600;

#[derive(CubeType, Clone, Copy)]
struct Hand {
    worker: u32,
    firm: u32,
    crew: u32,
    able: bool,
    hired: bool,
    standing: Code<UnionStanding>,
}

#[cube]
impl Hand {
    fn at(ledger: &Ledger<'_>, worker: u32) -> Self {
        let job = ledger.number(Field::Job, worker);
        let firm = assigned_row(job);
        let able = Earner { household: worker }.workers(ledger) > 0;
        Hand {
            worker,
            firm,
            crew: team(ledger, worker),
            able,
            hired: job > 0
                && able
                && ledger
                    .code::<EnterpriseState>(firm)
                    .before(EnterpriseState::Liquidating),
            standing: ledger.code::<UnionStanding>(worker),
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

    fn daily_bread(&self, ledger: &Ledger<'_>) -> u64 {
        u64::cast_from(HouseholdRation::new(ledger, self.worker).minimum())
            * u64::cast_from(ledger.number(Field::FoodPrice, self.worker))
    }

    fn fund_share(&self, ledger: &Ledger<'_>) -> u64 {
        let members = max(ledger.number(Field::UnionMembers, self.firm), self.crew);
        native(ledger.value(Field::StrikeFund, self.firm)) / u64::cast_from(members)
            * u64::cast_from(self.crew)
    }

    fn strike_pay(&self, ledger: &Ledger<'_>) -> u64 {
        min(self.fund_share(ledger), self.daily_bread(ledger))
    }

    fn daily_wages(&self, ledger: &Ledger<'_>) -> u64 {
        u64::cast_from(ledger.number(Field::Wage, self.firm))
            * u64::cast_from(shift_minutes(ledger, self.firm))
            * u64::cast_from(self.crew)
    }

    fn endurance(&self, ledger: &Ledger<'_>) -> u32 {
        let bread = max(self.daily_bread(ledger), 1);
        let means = native(ledger.value(Field::Cash, self.worker)) + self.fund_share(ledger);
        u32::cast_from(min(means / bread, u64::cast_from(LONGEST_HOLDOUT)))
    }

    fn grievance(&self, ledger: &Ledger<'_>) -> u32 {
        let cost =
            self.daily_bread(ledger) * u64::cast_from(LIVING_COST) / u64::cast_from(POLICY_SCALE);
        let income =
            native(ledger.value(Field::IncomeForecast, self.worker)) / u64::cast_from(POLICY_SCALE);
        let hardship = u32::cast_from(
            (cost - min(cost, income)) * u64::cast_from(POLICY_SCALE) / max(cost, 1),
        );
        let care = (ledger.number(Field::EquipmentCondition, self.firm)
            + ledger.number(Field::SafetyProvision, self.firm))
            / 2;
        let danger = select(self.hired, POLICY_SCALE - min(care, POLICY_SCALE), 0);
        let felt = (2 * hardship + ledger.number(Field::Fatigue, self.worker) + danger) / 4;
        (ledger.number(Field::Grievance, self.worker) * (GRIEVANCE_MEMORY - 1) + felt)
            / GRIEVANCE_MEMORY
    }

    fn canvassed(
        &self,
        ledger: &Ledger<'_>,
        rules: &LaborRules,
        grievance: u32,
    ) -> Code<UnionStanding> {
        let config = ledger.config;
        let density = density(
            ledger.number(Field::UnionMembers, self.firm),
            ledger.number(Field::Workforce, self.firm),
        );
        let intimidation = ledger.number(Field::Intimidation, self.firm);
        let joins = self.hired
            && self.standing.is(UnionStanding::Unorganized)
            && rules.happens(
                config,
                self.worker,
                rules.joining(grievance, density, intimidation),
                Chance::Joining,
            );
        let quits = self.hired
            && self.standing.is(UnionStanding::Member)
            && rules.happens(
                config,
                self.worker,
                rules.leaving(grievance, intimidation),
                Chance::Leaving,
            );
        let pardoned = self.standing.is(UnionStanding::Blacklisted)
            && rules.happens(
                config,
                self.worker,
                MILLION / rules.blacklist_days,
                Chance::Pardon,
            );
        let stranded = self.standing.is(UnionStanding::Striking) && !self.hired;
        Code::<UnionStanding>::select(
            quits || pardoned || !self.able,
            Code::<UnionStanding>::of(UnionStanding::Unorganized),
            Code::<UnionStanding>::select(
                joins || stranded,
                Code::<UnionStanding>::of(UnionStanding::Member),
                self.standing,
            ),
        )
    }
}

#[cube]
pub(crate) fn density(members: u32, workforce: u32) -> u32 {
    min(members * POLICY_SCALE / max(workforce, 1), POLICY_SCALE)
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct CanvassInput {
    pub rules: LaborRules,
    pub roll: Words,
    pub mood: Words,
}

#[system(threads)]
#[access(
    reads(
        Actor::cash,
        Actor::eligible_workers,
        Actor::enterprise_status,
        Actor::equipment_condition,
        Actor::fatigue,
        Actor::food_need,
        Actor::food_price,
        Actor::income_forecast,
        Actor::intimidation,
        Actor::job,
        Actor::medical_officers,
        Actor::nutrition_need,
        Actor::safety_provision,
        Actor::strike_fund,
        Actor::union_members,
        Actor::worker,
        Actor::workforce
    ),
    writes(Actor::grievance, Actor::union_standing)
)]
pub(crate) fn canvass_workers(books: Books, mut input: Config<CanvassInput>, members: Members) {
    let config = &books.config;
    let worker = members.item;
    if worker < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let visited = Hand::at(&ledger, worker);
        let grievance = visited.grievance(&ledger);
        let standing = visited.canvassed(&ledger, &input.value.rules, grievance);
        ledger.set_number(Field::Grievance, worker, grievance);
        ledger.set_code(worker, standing);
        let hand = Hand::at(&ledger, worker);
        let slots = ScatterSlots::new(config.first_firm);
        if hand.hired {
            let member_crew = select(hand.organized(), hand.crew, 0);
            slots.store(
                &mut input.value.roll,
                worker,
                hand.key(config),
                hand.crew,
                member_crew,
            );
            slots.store(
                &mut input.value.mood,
                worker,
                hand.key(config),
                member_crew * grievance,
                member_crew * hand.endurance(&ledger),
            );
        } else {
            slots.clear(&mut input.value.roll, worker);
            slots.clear(&mut input.value.mood, worker);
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
    fn fate(&self, ledger: &Ledger<'_>, rules: &LaborRules) -> Code<Fate> {
        let workplace = Workplace::at(ledger, self.firm);
        let organized = self.organized();
        let struck = organized && workplace.struck();
        let fed = native(ledger.value(Field::Cash, self.worker)) + self.strike_pay(ledger)
            >= self.daily_bread(ledger);
        let back = organized && self.standing.is(UnionStanding::Striking) && !workplace.struck();
        let beaten = back
            && workplace.dispute.is(Dispute::Defeat)
            && workplace.tactic.is_not(EmployerTactic::Tolerate);
        let informed_on = organized
            && workplace.tactic.is(EmployerTactic::Bust)
            && rules.happens(
                ledger.config,
                self.worker,
                rules.informers * (MILLION / POLICY_SCALE),
                Chance::Informing,
            );
        let resolved = Code::<Fate>::select(
            (beaten || informed_on) && !rules.protects(ledger.config, self.worker),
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

    fn dues(&self, ledger: &Ledger<'_>, rules: &LaborRules) -> u64 {
        let dues =
            self.daily_wages(ledger) * u64::cast_from(rules.dues) / u64::cast_from(POLICY_SCALE);
        let bread = self.daily_bread(ledger);
        let spared = native(ledger.value(Field::Cash, self.worker))
            >= dues + bread * u64::cast_from(SAVINGS_DAYS);
        let wanting = self.fund_share(ledger) < bread * u64::cast_from(LONGEST_HOLDOUT);
        select(spared && wanting, dues, 0u64)
    }

    fn targeted(&self, ledger: &Ledger<'_>, rules: &LaborRules) -> bool {
        let members = max(ledger.number(Field::UnionMembers, self.firm), 1);
        Workplace::at(ledger, self.firm)
            .tactic
            .is(EmployerTactic::Murder)
            && below(
                rules.draw(ledger.config, self.worker, Chance::Killing),
                members,
            ) < self.crew
    }

    fn lose_job(&self, ledger: &mut Ledger<'_>) {
        ledger.set_number(Field::Job, self.worker, 0);
        ledger.set_number(Field::JobDaysRemaining, self.worker, 0);
        ledger.set_code(
            self.worker,
            Code::<UnionStanding>::of(UnionStanding::Blacklisted),
        );
    }

    fn down_tools(&self, ledger: &mut Ledger<'_>) {
        let days = ledger.number(Field::JobDaysRemaining, self.worker);
        ledger.set_number(Field::JobDaysRemaining, self.worker, max(days, STRIKE_TERM));
        ledger.set_number(Field::Time, self.worker, 0);
        ledger.set_code(
            self.worker,
            Code::<UnionStanding>::of(UnionStanding::Striking),
        );
    }
}

#[cube]
fn wide(amount: u64) -> Ticks {
    ticks(u32::cast_from(amount), u32::cast_from(amount >> 32u64))
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct SidesInput {
    pub rules: LaborRules,
    pub toll: Words,
}

#[system(threads)]
#[access(
    reads(
        Actor::dispute,
        Actor::eligible_workers,
        Actor::employer_tactic,
        Actor::enterprise_status,
        Actor::food_need,
        Actor::food_price,
        Actor::labor_minutes,
        Actor::medical_officers,
        Actor::nutrition_need,
        Actor::opening_minutes,
        Actor::strike_fund,
        Actor::union_members,
        Actor::wage,
        Actor::worker
    ),
    writes(
        Actor::cash,
        Actor::job,
        Actor::job_days_remaining,
        Actor::marked_workers,
        Actor::time,
        Actor::union_standing
    )
)]
pub(crate) fn take_sides(books: Books, mut input: Config<SidesInput>, members: Members) {
    let config = &books.config;
    let worker = members.item;
    if worker < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let hand = Hand::at(&ledger, worker);
        let rules = input.value.rules;
        let cash = native(ledger.value(Field::Cash, worker));
        let mut moved = 0u64;
        match hand.fate(&ledger, &rules).bits() {
            Fate::WALKOUT => {
                moved = hand.strike_pay(&ledger);
                ledger.set(Field::Cash, worker, wide(cash + moved));
                hand.down_tools(&mut ledger);
            }
            Fate::SURRENDER => {
                ledger.set_code(
                    worker,
                    Code::<UnionStanding>::of(UnionStanding::Unorganized),
                );
            }
            Fate::RETURN => {
                ledger.set_code(worker, Code::<UnionStanding>::of(UnionStanding::Member));
            }
            Fate::DISMISSAL => {
                hand.lose_job(&mut ledger);
            }
            _ => {
                moved = select(hand.organized(), hand.dues(&ledger, &rules), 0u64);
                ledger.set(Field::Cash, worker, wide(cash - moved));
            }
        }
        let remaining = Hand::at(&ledger, worker);
        let victims = u32::cast_from(remaining.organized() && remaining.targeted(&ledger, &rules));
        ledger.set_number(Field::MarkedWorkers, worker, victims);
        let slots = ScatterSlots::new(config.first_firm);
        if hand.organized() {
            slots.store(
                &mut input.value.toll,
                worker,
                hand.key(config),
                victims,
                u32::cast_from(moved),
            );
        } else {
            slots.clear(&mut input.value.toll, worker);
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct MourningInput {
    pub verdicts: Verdicts,
    pub hangings: Words,
}

#[system(threads)]
#[access(
    reads(
        Actor::eligible_workers,
        Actor::enterprise_status,
        Actor::job,
        Actor::medical_officers,
        Actor::union_standing,
        Actor::worker
    ),
    writes(Actor::cash, Actor::grievance, Actor::marked_workers)
)]
pub(crate) fn mourn(
    books: Books,
    mut control: Control,
    input: Config<MourningInput>,
    members: Members,
) {
    let config = &books.config;
    let household = members.item;
    if household < config.first_firm {
        let mut ledger = Ledger::new(&books.words, config);
        let hand = Hand::at(&ledger, household);
        let key = hand.key(config);
        let outraged = hand.hired && input.value.verdicts.verdict(key).is(Verdict::Hanged);
        let killed = ledger.number(Field::MarkedWorkers, household);
        if outraged {
            let compensation =
                times(input.value.verdicts.compensation(key), killed).record(&mut control.words);
            ledger.increase(&mut control.words, Field::Cash, household, compensation);
            let grievance = ledger.number(Field::Grievance, household);
            ledger.set_number(
                Field::Grievance,
                household,
                min(grievance + OUTRAGE, POLICY_SCALE),
            );
        }
        let hanged = min(input.value.hangings.get(2 * household), 1);
        ledger.set_number(Field::MarkedWorkers, household, killed + hanged);
    }
}
