use super::codes::WordCode;
use super::{
    Actor, ActorKind, FIRM_RENT_GRACE_DAYS, Field, Good, HiringTerm, HousingState,
    ProductionMethod, Scenario, ScenarioConfig, State, StateColumn, Technique, company, demography,
    employment, enterprise, industry, landlords, property, research,
};
use anyhow::{Result, anyhow};

pub(crate) struct StateAudit<'a> {
    pub(super) state: &'a State,
}
impl<'a> StateAudit<'a> {
    pub(crate) fn new(scenario: &Scenario, state: &'a State) -> Result<Self> {
        let c = scenario.config();
        enterprise::OwnershipRegistry::new(state)?;
        company::CompanyRegistry::new(state)?;
        let shape = state.actors.len() >= scenario.actors()
            && state.values.len() == scenario.state_len_for(state.actors.len());
        match shape {
            true => Ok(()),
            false => Err(anyhow!("state shape does not match scenario")),
        }?;
        match scenario.aggregate_demography() {
            true => {
                demography::CohortPopulation::new(state)?;
            }
            _ => {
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
        let identities = state.actors.iter().enumerate().find_map(|(index, actor)| {
            let original = match index < scenario.actors() {
                true => {
                    actor.identity == scenario.actor(index).identity
                        && actor.kind == scenario.actor(index).kind
                }
                false => true,
            };
            let capacity = index >= scenario.actors()
                || actor.capacity == scenario.actor(index).capacity
                || (c.property.is_some()
                    && u128::from(actor.capacity)
                        == u128::from(state.get(Field::WorkersPerPlot, index))
                            * u128::from(state.get(Field::OccupiedPlots, index).max(1)))
                || state.get(Field::InstalledCapital, index) > 0
                || state.get(Field::EnterpriseStatus, index)
                    == enterprise::EnterpriseState::Closed as u64;
            let position = index >= scenario.actors()
                || actor.position == scenario.actor(index).position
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
                            .get(actor.owner as usize)
                            .is_some_and(|owner| owner.identity == share.household)
                    })
                });
            let admitted = original
                && capacity
                && position
                && owner
                && actor.owner < state.actors.len() as u32
                && actor.position.x < c.map_size
                && actor.position.y < c.map_size;
            (!admitted).then_some((actor, original, capacity, position, owner))
        });
        match identities {
            None => Ok(()),
            Some((actor, original, capacity, position, owner)) => Err(anyhow!(
                "invalid actor registry: {actor:?}; identity={original}, capacity={capacity}, position={position}, ownership={owner}"
            )),
        }?;
        match (0..state.actors.len())
            .find_map(|index| ActorRow::new(scenario, state, index).violation())
        {
            None => Ok(()),
            Some(violation) => Err(violation),
        }?;
        match StateInvariant::ALL
            .into_iter()
            .find(|invariant| !invariant.holds(scenario, state))
        {
            None => Ok(Self { state }),
            Some(invariant) => Err(anyhow!("state violates the {invariant:?} invariant")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RowInvariant {
    Limits,
    Job,
    Settled,
    Labor,
    Planning,
    Production,
    Role,
    DeliveryWindow,
    Quotes,
    Payroll,
    Recipe,
    Accounting,
}

impl RowInvariant {
    const ALL: [Self; 12] = [
        Self::Limits,
        Self::Job,
        Self::Settled,
        Self::Labor,
        Self::Planning,
        Self::Production,
        Self::Role,
        Self::DeliveryWindow,
        Self::Quotes,
        Self::Payroll,
        Self::Recipe,
        Self::Accounting,
    ];

    fn holds(self, row: &ActorRow) -> bool {
        match self {
            Self::Limits => row.limits(),
            Self::Job => row.job(),
            Self::Settled => row.settled(),
            Self::Labor => row.labor(),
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

    fn job(&self) -> bool {
        let Self {
            state, index: i, ..
        } = *self;
        let remaining = state.get(Field::JobDaysRemaining, i);
        match state.assigned(Field::Job, i).row() {
            None => remaining == 0,
            Some(firm) => {
                state.actors.kind(i).is_household()
                    && state
                        .actors
                        .get(firm)
                        .is_some_and(|actor| actor.kind.is_firm())
                    && (remaining <= 31
                        || HiringTerm::at_firm(state, firm, 0)
                            .is_ok_and(|term| remaining <= term as u64))
            }
        }
    }

    fn limits(&self) -> bool {
        let Self {
            state,
            config: c,
            index: i,
            ..
        } = *self;
        state.get(Field::HousingStatus, i) <= HousingState::Homeless as u64
            && state.get(Field::Landlord, i) <= state.actors.len() as u64
            && state.get(Field::RentPending, i) <= state.get(Field::RentTreasury, i)
            && state.get(Field::HousingAvailable, i)
                <= state
                    .get(Field::LivingMembers, i)
                    .max(u64::from(state.actors.at(i).capacity))
                    .max(1)
            && state.get(Field::MaintenanceDays, i) <= u64::from(landlords::MAINTENANCE_DAYS)
            && state.get(Field::Construction, i) == 0
            && state.get(StateColumn::Transit(Good::Construction), i) == 0
            && state.get(Field::RentOverdueDays, i) <= u64::from(FIRM_RENT_GRACE_DAYS)
            && state.get(Field::EquipmentCondition, i) <= 1000
            && state.get(Field::SafetyProvision, i) <= 900
            && state.get(Field::EnterpriseStatus, i) <= enterprise::EnterpriseState::Closed as u64
            && state.get(Field::EnterpriseModel, i) <= enterprise::EnterpriseModel::Store as u64
            && state.get(Field::FoodAccess, i) <= enterprise::FoodAccess::MatchingFailure as u64
            && state.get(Field::MillingRemainder, i) < c.food.map_or(1, |_| 5)
            && state.get(Field::BakingRemainder, i) < c.food.map_or(1, |_| 25)
            && state.get(Field::Fatigue, i) <= 1000
            && state.get(Field::Time, i) <= state.get(Field::HouseholdBudget, i).max(1440)
            && state.get(Field::Hours, i) <= state.get(Field::HouseholdBudget, i).max(1440)
            && state.get(Field::ResearchMinutes, i) <= 1440
            && state.get(Field::Employed, i) <= state.get(Field::EligibleWorkers, i).max(1)
            && state.get(Field::Employer, i) <= state.actors.len() as u64
    }

    fn settled(&self) -> bool {
        let Self {
            state, index: i, ..
        } = *self;
        [
            Field::Escrow,
            Field::Due,
            Field::Pipeline,
            Field::FreightEscrow,
        ]
        .into_iter()
        .all(|field| state.get(field, i) == 0)
    }

    fn labor(&self) -> bool {
        let Self {
            scenario,
            state,
            config: c,
            index: i,
            ref actor,
            ..
        } = *self;
        let daily_budget = u128::from(state.get(Field::HouseholdBudget, i));
        match (
            actor.kind,
            state.get(Field::Employed, i),
            state.get(Field::Employer, i),
        ) {
            (ActorKind::Household, 0, 0) => {
                state.get(Field::Hours, i) == 0
                    && u128::from(state.get(Field::Time, i))
                        + u128::from(state.get(Field::CartageMinutes, i))
                        + u128::from(state.get(Field::HomeMinutes, i))
                        + u128::from(state.get(Field::ResearchMinutes, i))
                        <= daily_budget
            }
            (ActorKind::Household, workers, employer)
                if workers > 0 && (1..=state.actors.len() as u64).contains(&employer) =>
            {
                let employer = (employer - 1) as usize;
                let employer_capacity = scenario.operating_capacity(state, employer);
                let labor_minutes = state.get(Field::LaborMinutes, employer);
                let commute = actor
                    .position
                    .distance(state.actors.at(employer).position)
                    .div_ceil(c.commute_speed)
                    * 2;
                let hours = state.get(Field::Hours, i);
                let travel = match hours {
                    0 => 0,
                    _ => commute,
                };
                state.actors.is_firm(employer)
                    && (hours == 0
                        || (employer_capacity > 0
                            && u128::from(hours)
                                == u128::from(labor_minutes) * u128::from(workers)))
                    && u128::from(hours)
                        + u128::from(state.get(Field::Time, i))
                        + u128::from(state.get(Field::CartageMinutes, i))
                        + u128::from(state.get(Field::HomeMinutes, i))
                        + u128::from(state.get(Field::ResearchMinutes, i))
                        + u128::from(travel) * u128::from(workers)
                        <= daily_budget
            }
            (ActorKind::Firm(_), 0, 0) => {
                state.get(Field::Hours, i) == 0 && state.get(Field::Time, i) == 0
            }
            _ => false,
        }
    }

    fn planning(&self) -> bool {
        let Self {
            state,
            index: i,
            capacity,
            ..
        } = *self;
        state.get(Field::Slots, i) <= state.get(Field::Plan, i)
            && state.get(Field::Plan, i) <= u64::from(capacity)
    }

    fn production(&self) -> bool {
        let Self {
            state,
            index: i,
            ref actor,
            capacity,
            ..
        } = *self;
        match (actor.kind, capacity) {
            (ActorKind::Firm(Good::Housing | Good::Railway), _) => true,
            (_, 0) => state.get(Field::Produced, i) == 0,
            _ => true,
        }
    }

    fn role(&self) -> bool {
        let Self {
            state,
            index: i,
            ref actor,
            ..
        } = *self;
        match actor.kind {
            ActorKind::Household => [Field::Slots, Field::Plan, Field::Produced]
                .into_iter()
                .all(|field| state.get(field, i) == 0),
            ActorKind::Firm(_) => [Field::Consumed, Field::Shortage]
                .into_iter()
                .all(|field| state.get(field, i) == 0),
        }
    }

    fn delivery_window(&self) -> bool {
        let Self {
            scenario,
            state,
            index: i,
            ..
        } = *self;
        let cleared_slot = ((state.day % scenario.ring() as u64 + scenario.ring() as u64 - 1)
            % scenario.ring() as u64) as usize;
        Good::ALL.into_iter().all(|good| {
            let slot = StateColumn::Shipment {
                good,
                slot: cleared_slot,
                ring: scenario.ring(),
            };
            state.get(slot, i) == 0
        })
    }

    fn quotes(&self) -> bool {
        let Self {
            state,
            config: c,
            index: i,
            ref actor,
            ..
        } = *self;
        match actor.kind {
            ActorKind::Household => state.get(Field::GrainQuote, i) <= u64::from(c.maximum_price),
            ActorKind::Firm(_) => {
                (1..=10_000).contains(&state.get(Field::Wage, i))
                    && (u64::from(c.minimum_price)..=u64::from(c.maximum_price))
                        .contains(&state.get(Field::Price, i))
            }
        }
    }

    fn payroll(&self) -> bool {
        let Self {
            state,
            config: c,
            index: i,
            ref actor,
            ..
        } = *self;
        match (&c.payroll, actor.kind) {
            (Some(_), ActorKind::Household) => state.get(Field::PayrollReserve, i) <= 2,
            (None, ActorKind::Household) => [
                Field::PayrollReserve,
                Field::TaxTreasury,
                Field::ChargeTreasury,
            ]
            .into_iter()
            .all(|field| state.get(field, i) == 0),
            _ => [
                Field::GrossIncome,
                Field::PayrollReserve,
                Field::TaxTreasury,
                Field::ChargeTreasury,
            ]
            .into_iter()
            .all(|field| state.get(field, i) == 0),
        }
    }

    fn recipe(&self) -> bool {
        let Self {
            scenario,
            state,
            config: c,
            index: i,
            ref actor,
            ..
        } = *self;
        match (
            actor.kind,
            enterprise::EnterpriseModel::at(state, i).is_merchant(),
        ) {
            (_, true) => {
                let minutes = state.get(Field::LaborMinutes, i);
                let workday = u64::from(c.work_cap.min(1440 - c.reserved_minutes));
                let batch_minutes = state.get(Field::BasicLaborMinutes, i);
                let batch_units = state.get(Field::BasicOutputTicks, i);
                state.get(Field::FirstInput, i) == 0
                    && state.get(Field::SecondInput, i) == 0
                    && (1..=1440).contains(&batch_minutes)
                    && (1..=100).contains(&batch_units)
                    && (1..=workday.max(batch_minutes)).contains(&minutes)
                    && minutes.is_multiple_of(batch_minutes)
                    && state.get(Field::OutputTicks, i) == minutes / batch_minutes * batch_units
            }
            (ActorKind::Firm(Good::Railway), false) => {
                (1..=1440).contains(&state.get(Field::LaborMinutes, i))
                    && state.get(Field::FirstInput, i) == 0
                    && state.get(Field::SecondInput, i) == 0
                    && state.get(Field::InputTicks, i) == 0
                    && state.get(Field::OutputTicks, i) == 1
            }
            (ActorKind::Firm(Good::Housing), false) => {
                actor.capacity == 0
                    && state.get(Field::LaborMinutes, i) == 0
                    && state.get(Field::FirstInput, i) == Good::Construction as u64
                    && state.get(Field::SecondInput, i) == 0
                    && (1..=100).contains(&state.get(Field::OutputTicks, i))
                    && (1..=100).contains(&state.get(Field::InputTicks, i))
            }
            (ActorKind::Household, false) => [
                Field::LaborMinutes,
                Field::InputTicks,
                Field::OutputTicks,
                Field::FirstInput,
                Field::SecondInput,
                Field::ActiveMethod,
            ]
            .into_iter()
            .all(|field| state.get(field, i) == 0),
            (ActorKind::Firm(Good::Flour), false) if c.historical_mills() => {
                let method = state.get(Field::ActiveMethod, i);
                let mill = match method {
                    0 => Some(super::food::FlourMill::TraditionalWindmill),
                    value
                        if value == ProductionMethod::SteamMilling as u64
                            && state.get(Field::MillSteamAccess, i) == 1
                            && actor.capacity >= super::food::FlourMill::MEDIUM_CAPACITY =>
                    {
                        Some(super::food::FlourMill::SteamMill)
                    }
                    _ => None,
                };
                mill.is_some_and(|mill| {
                    let recipe = mill.recipe(c);
                    let basic = super::food::FlourMill::TraditionalWindmill.recipe(c);
                    state.get(Field::BasicOutputTicks, i) == u64::from(basic.technique.output_ticks)
                        && state.get(Field::BasicInputTicks, i)
                            == u64::from(basic.technique.input_ticks)
                        && state.get(Field::BasicFirstInput, i) == Good::Grain as u64
                        && state.get(Field::BasicSecondInput, i) == 0
                        && state.get(Field::BasicLaborMinutes, i)
                            == u64::from(recipe.technique.labor_minutes)
                        && (1..=u64::from(c.work_cap)).contains(&state.get(Field::LaborMinutes, i))
                        && state.get(Field::InputTicks, i)
                            == u64::from(recipe.technique.input_ticks)
                        && state.get(Field::OutputTicks, i)
                            == u64::from(recipe.technique.output_ticks)
                        && state.get(Field::FirstInput, i) == Good::Grain as u64
                        && state.get(Field::SecondInput, i)
                            == recipe.inputs[1].map_or(0, |good| good as u64)
                })
            }
            (ActorKind::Firm(good), false) => {
                ProductionMethod::optional(state.get(Field::ActiveMethod, i))
                    .and_then(|method| match i < scenario.actors() {
                        true => scenario.production_recipe(i, method),
                        false => Ok(industry::Recipe {
                            technique: Technique::new(
                                state.get(Field::LaborMinutes, i) as u32,
                                state.get(Field::InputTicks, i) as u32,
                                state.get(Field::OutputTicks, i) as u32,
                            )?,
                            inputs: good.inputs(),
                        }),
                    })
                    .is_ok_and(|recipe| {
                        state.get(Field::LaborMinutes, i)
                            == u64::from(recipe.technique.labor_minutes)
                            && state.get(Field::InputTicks, i)
                                == u64::from(recipe.technique.input_ticks)
                            && state.get(Field::OutputTicks, i)
                                == u64::from(recipe.technique.output_ticks)
                            && state.get(Field::FirstInput, i)
                                == recipe.inputs[0].map_or(0, |good| good as u64)
                            && state.get(Field::SecondInput, i)
                                == recipe.inputs[1].map_or(0, |good| good as u64)
                    })
            }
        }
    }

    fn accounting(&self) -> bool {
        let Self {
            state, index: i, ..
        } = *self;
        let used = Good::ALL
            .into_iter()
            .map(|good| u128::from(state.get(StateColumn::Used(good), i)))
            .sum::<u128>();
        used == u128::from(state.get(Field::Used, i))
            && state.get(StateColumn::Consumption(Good::Bread), i) == state.get(Field::Consumed, i)
    }
}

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

impl StateInvariant {
    const ALL: [Self; 7] = [
        Self::Land,
        Self::InitialPopulation,
        Self::Research,
        Self::Identities,
        Self::Date,
        Self::OpeningCash,
        Self::OpeningGoods,
    ];

    fn holds(self, scenario: &Scenario, state: &State) -> bool {
        let c = scenario.config();
        match self {
            Self::Land => land_within_limit(scenario, state),
            Self::InitialPopulation => {
                state.initial_population
                    == match c.demography.people.is_empty() {
                        true => {
                            u64::from(c.population_size())
                                * u64::from(c.demography.initial_household_members)
                        }
                        false => c.demography.people.len() as u64,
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
            Self::Identities => state
                .actors
                .iter()
                .map(|actor| actor.identity)
                .chain(state.people.iter().map(|person| person.identity))
                .all(|identity| identity < state.next_identity),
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
            u64::from(employment::InitialSettlement::new(c).farmers(c.population_size()))
                * u64::from(c.demography.initial_household_members.div_ceil(2))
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
