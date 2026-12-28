use super::codes::WordCode;
use super::{
    Actor, ActorKind, ColumnIndex, DemographicRecords, FIRM_RENT_GRACE_DAYS, Field, Good,
    HiringTerm, HousingState, LayoutColumn, MillModel, ProductionMethod, Review, Scenario,
    ScenarioConfig, State, StateColumn, Statute, Technique, company, crews, demography, employment,
    enterprise,
    food::FlourMill,
    industry,
    inputs::InputTicks,
    labor::{Dispute, EmployerTactic, UnionStanding},
    property, railway, research,
    shifts::{Counter, DAY_MINUTES, Handling, MAXIMUM_WORKDAY, Trade},
};
use anyhow::{Context, Result, anyhow};

pub struct StateAudit<'a> {
    pub(super) state: &'a State,
}
impl<'a> StateAudit<'a> {
    pub fn new(scenario: &Scenario, state: &'a State) -> Result<Self> {
        let c = scenario.config();
        enterprise::OwnershipRegistry::new(state)?;
        company::CompanyRegistry::new(state)?;
        let shape = state.actors.len() >= scenario.actors()
            && state.values.len() == scenario.state_len_for(state.actors.len());
        shape
            .then_some(())
            .context("state shape does not match scenario")?;
        match scenario.demographic_records() {
            DemographicRecords::Cohorts => {
                demography::CohortPopulation::new(state)?;
            }
            DemographicRecords::Registry => {
                demography::PersonRegistry::new(state)?;
            }
        }
        c.railway.audit(state)?;
        scenario.rail_geography().audit(scenario, state)?;
        property::PropertySnapshot::from_state(scenario, state)?;
        let ownership = state
            .ownership
            .iter()
            .map(|entry| (entry.firm, entry))
            .collect::<std::collections::HashMap<_, _>>();
        let reviewed = Review::begun(scenario, state.actors.len(), state.day);
        let identities = state.actors.iter().enumerate().find_map(|(index, actor)| {
            let opening = scenario.opening_actor(index);
            let original = opening.as_ref().is_none_or(|opening| {
                actor.identity == opening.identity && actor.kind == opening.kind
            });
            let capacity = opening.as_ref().is_none_or(|opening| {
                actor.capacity == opening.capacity
                    || (actor.kind == ActorKind::Firm(Good::Railway)
                        && (opening.capacity..=railway::most_crews(actor.establishments.open))
                            .contains(&actor.capacity))
            }) || (c.property.is_some()
                && u128::from(actor.capacity)
                    == u128::from(state.get(Field::WorkersPerPlot, index))
                        * u128::from(state.get(Field::OccupiedPlots, index).max(1)))
                || opening
                    .as_ref()
                    .is_some_and(|opening| actor.establishments != opening.establishments)
                || (reviewed && actor.kind.is_firm())
                || state.get(Field::InstalledCapital, index) > 0
                || state.get(Field::EnterpriseStatus, index)
                    == enterprise::EnterpriseState::Closed as u64;
            let position = opening
                .as_ref()
                .is_none_or(|opening| actor.position == opening.position)
                || (u64::from(actor.position.x) == state.get(Field::MoveX, index)
                    && u64::from(actor.position.y) == state.get(Field::MoveY, index))
                || (state.get(Field::MoveDue, index) > 0
                    && u64::from(actor.position.x) == state.get(Field::PreviousX, index)
                    && u64::from(actor.position.y) == state.get(Field::PreviousY, index));
            let owner = actor.kind.is_household()
                || ownership.get(&actor.identity).is_some_and(|ownership| {
                    ownership.shares.iter().any(|share| {
                        state
                            .actors
                            .get(actor.owner.0)
                            .is_some_and(|owner| owner.identity == share.household)
                    })
                });
            let admitted = original
                && capacity
                && position
                && owner
                && actor.owner.0 < state.actors.len()
                && actor.position.on_map(c.map_size);
            (!admitted).then_some((actor, original, capacity, position, owner))
        });
        if let Some((actor, original, capacity, position, owner)) = identities {
            Err(anyhow!(
                "invalid actor registry: {actor:?}; identity={original}, capacity={capacity}, position={position}, ownership={owner}"
            ))?;
        }
        (0..state.actors.len())
            .find_map(|index| ActorRow::new(scenario, state, index).violation())
            .map_or(Ok(()), Err)?;
        match StateInvariant::ALL
            .into_iter()
            .find(|invariant| !invariant.holds(scenario, state))
        {
            None => Ok(Self { state }),
            Some(invariant) => Err(anyhow!("state violates the {invariant:?} invariant")),
        }
    }
}

enumerated! {
    #[derive(Clone, Copy, Debug)]
    enum RowInvariant {
        Limits,
        Job,
        Settled,
        Labor,
        Rest,
        Medicine,
        Opening,
        Planning,
        Production,
        Role,
        DeliveryWindow,
        Quotes,
        Payroll,
        Recipe,
        Accounting,
    }
}

impl RowInvariant {
    fn holds(self, row: &ActorRow) -> bool {
        match self {
            Self::Limits => row.limits(),
            Self::Job => row.job(),
            Self::Settled => row.settled(),
            Self::Labor => row.labor(),
            Self::Rest => row.rest(),
            Self::Medicine => row.medicine(),
            Self::Opening => row.opening(),
            Self::Planning => row.planning(),
            Self::Production => row.production(),
            Self::Role => row.role(),
            Self::DeliveryWindow => row.delivery_window(),
            Self::Quotes => row.quotes(),
            Self::Payroll => row.payroll(),
            Self::Recipe => row.recipe(),
            Self::Accounting => row.accounting(),
        }
    }
}

struct ActorRow<'s> {
    scenario: &'s Scenario,
    state: &'s State,
    config: &'s ScenarioConfig,
    index: usize,
    actor: Actor,
    capacity: u32,
}

impl<'s> ActorRow<'s> {
    fn new(scenario: &'s Scenario, state: &'s State, index: usize) -> Self {
        Self {
            scenario,
            state,
            config: scenario.config(),
            index,
            actor: state.actors.at(index),
            capacity: scenario.operating_capacity(state, index),
        }
    }

    fn violation(&self) -> Option<anyhow::Error> {
        RowInvariant::ALL
            .into_iter()
            .find(|invariant| !invariant.holds(self))
            .map(|invariant| {
                anyhow!(
                    "actor {} at row {} violates the {invariant:?} invariant",
                    self.actor.identity,
                    self.index
                )
            })
    }

    fn get(&self, column: impl Into<ColumnIndex>) -> u64 {
        self.state.get(column, self.index)
    }

    fn all_zero<const N: usize>(&self, fields: [Field; N]) -> bool {
        fields.into_iter().all(|field| self.get(field) == 0)
    }

    fn job(&self) -> bool {
        let actors = &self.state.actors;
        let remaining = self.get(Field::JobDaysRemaining);
        match self.state.assigned(Field::Job, self.index).row() {
            None => remaining == 0,
            Some(firm) => {
                self.actor.kind.is_household()
                    && actors.get(firm).is_some_and(|actor| actor.kind.is_firm())
                    && (remaining <= 31
                        || HiringTerm::at_firm(self.state, firm, 0)
                            .is_ok_and(|term| remaining <= term as u64))
            }
        }
    }

    fn limits(&self) -> bool {
        let actors = self.state.actors.len() as u64;
        let food = self.config.food;
        self.get(Field::HousingStatus) <= HousingState::Homeless as u64
            && self.get(Field::Landlord) <= actors
            && self.get(Field::RentPending) <= self.get(Field::RentTreasury)
            && self.get(Field::HousingAvailable)
                <= self
                    .get(Field::LivingMembers)
                    .max(u64::from(self.actor.capacity))
                    .max(1)
            && self.homes_have_landlords()
            && self.get(Field::MaintenanceDays) <= u64::from(property::REPAIR_CYCLE_DAYS)
            && self.get(Field::Construction) == 0
            && self.get(StateColumn::Transit(Good::Construction)) == 0
            && self.get(Field::RentOverdueDays) <= u64::from(FIRM_RENT_GRACE_DAYS)
            && self.get(Field::EquipmentCondition) <= 1000
            && self.get(Field::SafetyProvision) <= 900
            && self.get(Field::EnterpriseStatus) <= enterprise::EnterpriseState::Closed as u64
            && self.get(Field::EnterpriseModel) <= enterprise::EnterpriseModel::Store as u64
            && self.get(Field::FoodAccess) <= enterprise::FoodAccess::MatchingFailure as u64
            && self.get(Field::Miller) <= actors
            && self.get(Field::BakingRemainder) < food.map_or(1, |_| 25)
            && self.get(Field::Fatigue) <= 1000
            && self.get(Field::Time) <= self.get(Field::HouseholdBudget).max(1440)
            && self.get(Field::Hours) <= self.get(Field::HouseholdBudget).max(1440)
            && self.get(Field::ResearchMinutes) <= 1440 * self.get(Field::LivingMembers).max(1)
            && self.get(Field::Employed) <= self.get(Field::EligibleWorkers).max(1)
            && self.get(Field::Employer) <= actors
            && self.get(Field::UnionStanding) <= UnionStanding::Blacklisted as u64
            && self.get(Field::Dispute) <= Dispute::Defeat as u64
            && self.get(Field::EmployerTactic) <= EmployerTactic::Murder as u64
            && self.get(Field::Grievance) <= 1000
            && self.get(Field::Intimidation) <= 1000
            && self.get(Field::Notoriety) <= 1000
            && self.get(Field::UnionMembers) <= self.workforce()
            && self.get(Field::StruckMembers) <= self.get(Field::UnionMembers)
            && self.get(Field::StruckFirms)
                + self.get(Field::AgreedFirms)
                + self.get(Field::BeatenFirms)
                <= u64::from(self.actor.establishments.founded())
            && self.get(Field::UnionClustering) <= 1000
    }

    fn homes_have_landlords(&self) -> bool {
        match self.actor.kind {
            ActorKind::Firm(_) => true,
            ActorKind::Household => crews::homes_held(self.state, self.index)
                .is_none_or(|homes| homes >= self.get(Field::HousingAvailable)),
        }
    }

    fn workforce(&self) -> u64 {
        match self.actor.kind {
            ActorKind::Household => self.get(Field::EligibleWorkers).max(1),
            ActorKind::Firm(_) => self.get(Field::Workforce),
        }
    }

    fn settled(&self) -> bool {
        self.all_zero([
            Field::Escrow,
            Field::Due,
            Field::Pipeline,
            Field::FreightEscrow,
        ])
    }

    fn labor(&self) -> bool {
        let Self {
            scenario, state, ..
        } = *self;
        let daily_budget = u128::from(self.get(Field::HouseholdBudget));
        let hours = self.get(Field::Hours);
        let other_minutes = [
            Field::Time,
            Field::MedicalMinutes,
            Field::CartageMinutes,
            Field::HomeMinutes,
            Field::ResearchMinutes,
        ]
        .into_iter()
        .map(|field| u128::from(self.get(field)))
        .sum::<u128>();
        match (
            self.actor.kind,
            self.get(Field::Employed),
            self.get(Field::Employer),
        ) {
            (ActorKind::Household, 0, 0) => hours == 0 && other_minutes <= daily_budget,
            (ActorKind::Household, workers, employer) if workers > 0 && !state.crews.is_empty() => {
                state.actors.is_firm((employer - 1) as usize)
                    && u128::from(hours) + other_minutes <= daily_budget
            }
            (ActorKind::Household, workers, employer)
                if workers > 0 && (1..=state.actors.len() as u64).contains(&employer) =>
            {
                let employer = (employer - 1) as usize;
                let employer_capacity = scenario.operating_capacity(state, employer);
                let commute = self
                    .actor
                    .position
                    .distance(state.actors.at(employer).position)
                    .div_ceil(self.config.commute_speed)
                    * 2;
                let travel = match hours {
                    0 => 0,
                    _ => commute,
                };
                state.actors.is_firm(employer)
                    && (hours == 0
                        || (employer_capacity > 0
                            && u128::from(hours)
                                == u128::from(state.shift_minutes(employer)) * u128::from(workers)))
                    && u128::from(hours) + other_minutes + u128::from(travel) * u128::from(workers)
                        <= daily_budget
            }
            (ActorKind::Firm(_), 0, 0) => hours == 0 && self.get(Field::Time) == 0,
            _ => false,
        }
    }

    fn rest(&self) -> bool {
        let paid = self.get(Field::Hours)
            + self.get(Field::MedicalMinutes)
            + self.get(Field::ResearchMinutes);
        let longest = u64::from(MAXIMUM_WORKDAY);
        match (self.actor.kind, self.config.people) {
            (ActorKind::Household, Some(_)) => {
                let workers = self.get(Field::EligibleWorkers) + self.get(Field::MedicalOfficers);
                paid + self.get(Field::HomeMinutes) + self.get(Field::CartageMinutes)
                    <= workers * longest
            }
            (ActorKind::Household, None) => paid <= longest,
            (ActorKind::Firm(_), _) => {
                self.get(Field::LaborMinutes) == 0
                    || self.state.shift_minutes(self.index) <= longest
            }
        }
    }

    fn medicine(&self) -> bool {
        let funded = self.state.legislation.setting(Statute::Healthcare) > 0;
        let minutes = self.get(Field::MedicalMinutes);
        let pay = self.get(Field::PublicPay);
        let officers = self.get(Field::MedicalOfficers).max(1);
        let practice = u64::from(Trade::Practice.minutes()).min(self.workday());
        match (self.actor.kind, funded) {
            (ActorKind::Household, true) => {
                minutes <= officers * practice
                    && match minutes {
                        0 => pay == 0,
                        worked => pay > 0 && pay.is_multiple_of(worked),
                    }
            }
            _ => self.all_zero([
                Field::MedicalOfficers,
                Field::MedicalMinutes,
                Field::MedicalCare,
                Field::PublicPay,
            ]),
        }
    }

    fn workday(&self) -> u64 {
        self.state.legislation.workday().into()
    }

    fn planning(&self) -> bool {
        self.get(Field::Slots) <= self.get(Field::Plan)
            && self.get(Field::Plan) <= self.daily_shifts()
    }

    fn longest_workday(&self) -> u64 {
        u64::from(
            self.config
                .work_cap
                .min(DAY_MINUTES - self.config.reserved_minutes),
        )
    }

    fn handling(&self) -> Handling {
        Handling {
            minutes: self.get(Field::BasicLaborMinutes),
            units: self.get(Field::BasicOutputTicks),
        }
    }

    fn counter(&self) -> Counter {
        Counter::new(
            self.handling(),
            self.get(Field::OpeningMinutes),
            self.longest_workday(),
            self.workday(),
        )
    }

    fn daily_shifts(&self) -> u64 {
        let positions = u64::from(self.capacity);
        match enterprise::EnterpriseModel::at(self.state, self.index).is_merchant() {
            true => self
                .counter()
                .roster(positions, self.get(Field::OutputTicks)),
            false => self
                .state
                .business_day(self.index)
                .roster(positions, self.get(Field::LaborMinutes)),
        }
    }

    fn opening(&self) -> bool {
        let model = enterprise::EnterpriseModel::at(self.state, self.index);
        self.get(Field::OpeningMinutes)
            == Trade::of(self.actor.kind, model)
                .map_or(0, |trade| u64::from(trade.opening_minutes()))
    }

    fn production(&self) -> bool {
        matches!(
            self.actor.kind,
            ActorKind::Firm(Good::Housing | Good::Railway)
        ) || self.capacity > 0
            || self.get(Field::Produced) == 0
    }

    fn role(&self) -> bool {
        match self.actor.kind {
            ActorKind::Household => self.all_zero([
                Field::Slots,
                Field::Plan,
                Field::Produced,
                Field::Dispute,
                Field::StruckMembers,
                Field::StrikeFund,
            ]),
            ActorKind::Firm(_) => self.all_zero([
                Field::Consumed,
                Field::Shortage,
                Field::UnionStanding,
                Field::MarkedWorkers,
            ]),
        }
    }

    fn delivery_window(&self) -> bool {
        let layout = self.scenario.layout();
        let ring = layout.ring() as u64;
        let slot = ((self.state.day % ring + ring - 1) % ring) as usize;
        Good::ALL
            .into_iter()
            .all(|good| self.get(layout.column(LayoutColumn::Shipment { good, slot })) == 0)
    }

    fn quotes(&self) -> bool {
        let limit = u64::from(crate::arithmetic::PRICE_LIMIT);
        match self.actor.kind {
            ActorKind::Household => self.get(Field::GrainQuote) <= limit,
            ActorKind::Firm(_) => {
                (1..=10_000).contains(&self.get(Field::Wage))
                    && (u64::from(self.config.minimum_price.get())..=limit)
                        .contains(&self.get(Field::Price))
            }
        }
    }

    fn payroll(&self) -> bool {
        match (&self.config.payroll, self.actor.kind) {
            (Some(_), ActorKind::Household) => self.get(Field::PayrollReserve) <= 2,
            (None, ActorKind::Household) => self.all_zero([
                Field::PayrollReserve,
                Field::TaxTreasury,
                Field::ChargeTreasury,
            ]),
            _ => self.all_zero([
                Field::GrossIncome,
                Field::PayrollReserve,
                Field::TaxTreasury,
                Field::ChargeTreasury,
            ]),
        }
    }

    fn recipe(&self) -> bool {
        let Self {
            scenario,
            config: c,
            index,
            ref actor,
            ..
        } = *self;
        match (
            actor.kind,
            enterprise::EnterpriseModel::at(self.state, index).is_merchant(),
        ) {
            (_, true) => {
                let minutes = self.get(Field::LaborMinutes);
                let customary = self.handling();
                let counter = self.counter();
                let batches = minutes / counter.batch.minutes.max(1);
                let unopened = self.get(Field::Plan) == 0
                    && minutes == customary.minutes
                    && self.get(Field::OutputTicks) == customary.units;
                self.all_zero([Field::FirstInput, Field::SecondInput])
                    && (1..=1440).contains(&customary.minutes)
                    && (1..=u64::from(crate::shifts::MAXIMUM_SHIFT_UNITS))
                        .contains(&customary.units)
                    && (unopened
                        || ((1..=counter.longest).contains(&batches)
                            && minutes == batches * counter.batch.minutes
                            && self.get(Field::OutputTicks) == batches * counter.batch.units))
            }
            (ActorKind::Firm(Good::Railway), false) => {
                (1..=1440).contains(&self.get(Field::LaborMinutes))
                    && self.all_zero([
                        Field::FirstInput,
                        Field::SecondInput,
                        Field::FirstInputTicks,
                        Field::SecondInputTicks,
                    ])
                    && self.get(Field::OutputTicks) == 1
            }
            (ActorKind::Firm(Good::Housing), false) => {
                actor.capacity == 0
                    && self.all_zero([Field::LaborMinutes, Field::SecondInput])
                    && self.get(Field::FirstInput) == Good::Construction as u64
                    && (1..=100).contains(&self.get(Field::OutputTicks))
                    && (1..=100).contains(&self.get(Field::FirstInputTicks))
            }
            (ActorKind::Household, false) => self.all_zero([
                Field::LaborMinutes,
                Field::FirstInputTicks,
                Field::SecondInputTicks,
                Field::OutputTicks,
                Field::FirstInput,
                Field::SecondInput,
                Field::ActiveMethod,
            ]),
            (ActorKind::Firm(Good::Flour), false) if c.mill_model() == MillModel::Historical => {
                let mill = match self.get(Field::ActiveMethod) {
                    0 => Some(FlourMill::TraditionalWindmill),
                    value
                        if value == ProductionMethod::SteamMilling as u64
                            && self.get(Field::MillSteamAccess) == 1
                            && FlourMill::steam_capable(self.get(Field::WorkersPerPlot) as u32) =>
                    {
                        Some(FlourMill::SteamMill)
                    }
                    _ => None,
                };
                mill.is_some_and(|mill| {
                    let recipe = mill.recipe(c);
                    let basic = FlourMill::TraditionalWindmill.recipe(c).technique;
                    self.get(Field::BasicOutputTicks) == u64::from(basic.output_ticks)
                        && self.get(Field::BasicFirstInputTicks)
                            == u64::from(basic.input_ticks.first())
                        && self.get(Field::BasicFirstInput) == Good::Grain as u64
                        && self.get(Field::BasicSecondInput) == 0
                        && self.get(Field::BasicLaborMinutes)
                            == u64::from(recipe.technique.labor_minutes)
                        && (1..=u64::from(c.work_cap)).contains(&self.get(Field::LaborMinutes))
                        && recipe.columns().into_iter().all(|(field, value)| {
                            field == Field::LaborMinutes || self.get(field) == value
                        })
                })
            }
            (ActorKind::Firm(good), false) => {
                ProductionMethod::optional(self.get(Field::ActiveMethod))
                    .and_then(|method| {
                        if index < scenario.actors() {
                            scenario.production_recipe(index, method)
                        } else {
                            Ok(industry::Recipe {
                                technique: Technique::batch(
                                    self.get(Field::LaborMinutes) as u32,
                                    self.get(Field::BatchCrew) as u32,
                                    InputTicks::slots(
                                        self.get(Field::FirstInputTicks) as u32,
                                        self.get(Field::SecondInputTicks) as u32,
                                    ),
                                    self.get(Field::OutputTicks) as u32,
                                )?,
                                inputs: good.inputs(),
                            })
                        }
                    })
                    .is_ok_and(|recipe| {
                        recipe
                            .columns()
                            .into_iter()
                            .all(|(field, value)| self.get(field) == value)
                    })
            }
        }
    }

    fn accounting(&self) -> bool {
        let used = Good::ALL
            .into_iter()
            .map(|good| u128::from(self.get(StateColumn::Used(good))))
            .sum::<u128>();
        used == u128::from(self.get(Field::Used))
            && self.get(StateColumn::Consumption(Good::Bread)) == self.get(Field::Consumed)
    }
}

enumerated! {
    #[derive(Clone, Copy, Debug)]
    enum StateInvariant {
        Land,
        InitialPopulation,
        Research,
        Identities,
        Date,
        OpeningCash,
        OpeningGoods,
    }
}

impl StateInvariant {
    fn holds(self, scenario: &Scenario, state: &State) -> bool {
        let c = scenario.config();
        match self {
            Self::Land => land_within_limit(scenario, state),
            Self::InitialPopulation => {
                state.initial_population
                    == match c.demography.people.as_slice() {
                        [] => {
                            u64::from(c.population_size())
                                * u64::from(c.demography.initial_household_members)
                        }
                        people => people.len() as u64,
                    }
            }
            Self::Research => match (&c.research, &state.research) {
                (None, None) => true,
                (Some(_), None) => state.day == 0,
                (Some(_), Some(snapshot)) => {
                    snapshot.profile == research::RESEARCH_PROFILE && !snapshot.words.is_empty()
                }
                (None, Some(_)) => false,
            },
            Self::Identities => {
                state
                    .actors
                    .iter()
                    .all(|actor| actor.identity < state.next_identity.actor())
                    && state
                        .people
                        .iter()
                        .all(|person| person.identity < state.next_identity.person())
            }
            Self::Date => state.day <= u64::from(u32::MAX) - scenario.ring() as u64,
            Self::OpeningCash => state.initial_cash == scenario.opening_totals().cash,
            Self::OpeningGoods => state.initial_goods == scenario.opening_totals().goods,
        }
    }
}

fn land_within_limit(scenario: &Scenario, state: &State) -> bool {
    let c = scenario.config();
    let commercial_land = c.food.map_or(0, |food| {
        (scenario.population_rows()..scenario.actors())
            .filter(|&index| {
                scenario.actor(index).kind == ActorKind::Firm(Good::Grain)
                    && scenario.merchant(scenario.actor(index).identity).is_none()
            })
            .map(|index| food.hectares(scenario.actor(index).capacity, scenario.technique(index)))
            .sum::<u64>()
    });
    let land_limit = match &c.land_access {
        Some(land) => u64::from(land.total_plots),
        None => {
            let settlement = employment::InitialSettlement::new(c);
            settlement.plots(c, u64::from(settlement.farmers(c.population_size())))
                + commercial_land
        }
    };
    let land = (0..state.actors.len())
        .map(|index| {
            let consolidated = match (&c.property, state.actors.kind(index)) {
                (None, ActorKind::Firm(Good::Grain)) => {
                    state.get(Field::OccupiedPlots, index) + state.get(Field::FarmHectares, index)
                }
                _ => 0,
            };
            u128::from(state.get(Field::LandPlots, index)) + u128::from(consolidated)
        })
        .sum::<u128>();
    land <= u128::from(land_limit)
}
