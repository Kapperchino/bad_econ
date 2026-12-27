use super::placement::{MarketQuery, MerchantMarkets};
use super::{assets::TransferableAssets, opportunities, shares::SHARE_UNITS};
use anyhow::{Context, Result};
use bad_econ_domain::enumerated;
use bad_econ_domain::{
    Actor, ActorKind, AssignedRow, Establishments, Field, Identity, Row, Scenario, State,
    demography::PersonIdentity,
    enterprise::{EnterpriseModel, EnterpriseState, Ownership, OwnershipShare},
    industry::Plant,
    property::{AssignedRegion, ProjectStatus, PropertyUse, REPAIR_CYCLE_DAYS},
    storage,
};
use bad_econ_world::registry::HouseholdFormation;
use bad_econ_world::registry::request::{HouseholdSplit, RequestKind, RequestWord};
use std::ops::Range;

fn resize_values(state: &mut State, scenario: &Scenario, actors: usize) {
    let before = state.actors.len();
    if actors > before {
        let fields = match (before, &scenario.config().finance) {
            (1.., None) => state.values.len() / before,
            _ => scenario.fields(),
        };
        state.values = state.values.with_rows(fields, before, actors);
        if !state.commercial_history.is_empty() {
            state.commercial_history.extend(std::iter::repeat_n(
                0,
                (actors - before) * bad_econ_domain::commerce::PORTFOLIO_WORDS,
            ));
        }
        if !state.chapters.is_empty() {
            let chapters = scenario.config().chapters() as usize;
            state.chapters.extend(std::iter::repeat_n(
                0,
                (actors - before) * chapters * bad_econ_domain::labor::CHAPTER_WORDS,
            ));
        }
        if !state.crews.is_empty() {
            state.crews.extend(std::iter::repeat_n(
                0,
                (actors - before) * bad_econ_domain::CREW_WORDS,
            ));
        }
        if !state.purses.is_empty() {
            state.purses.extend(std::iter::repeat_n(
                0,
                (actors - before) * bad_econ_domain::PURSE_WORDS,
            ));
        }
    }
}

struct NewActorSlot {
    offset: usize,
    identity: Identity,
}

fn append_actors(
    state: &mut State,
    scenario: &Scenario,
    count: usize,
    exhausted: &'static str,
    actor: impl Fn(&State, NewActorSlot) -> Actor,
) -> Result<Range<usize>> {
    let before = state.actors.len();
    let after = before + count;
    let next_identity = state.next_identity.advanced(count).context(exhausted)?;
    let additions = state
        .next_identity
        .actors_until(next_identity)
        .enumerate()
        .map(|(offset, identity)| actor(state, NewActorSlot { offset, identity }))
        .collect::<Vec<_>>();
    resize_values(state, scenario, after);
    state.actors.extend(additions);
    state.next_identity = next_identity;
    Ok(before..after)
}

pub fn enter(state: &mut State, scenario: &Scenario, requests: &[RequestWord]) -> Result<usize> {
    let markets = MerchantMarkets::read(
        state,
        &state.actors,
        scenario,
        &MarketQuery::of(state, requests),
    )?;
    enter_markets(state, scenario, requests, &markets)
}

pub fn enter_markets(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
    markets: &MerchantMarkets,
) -> Result<usize> {
    let entries = requests
        .iter()
        .enumerate()
        .filter(|(_, request)| request.enters_enterprise())
        .map(|(owner, &request)| {
            opportunities::EntryPlan::new(state, scenario, markets, owner, request)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let rows = append_actors(
        state,
        scenario,
        entries.len(),
        "enterprise identity capacity exhausted",
        |_, slot| {
            let entry = &entries[slot.offset];
            Actor {
                identity: slot.identity,
                position: entry.position,
                kind: ActorKind::Firm(entry.good),
                owner: Row(entry.owner),
                capacity: entry.crew,
                establishments: Establishments::ONE,
            }
        },
    )?;
    rows.zip(&entries)
        .try_for_each(|(firm, entry)| open_enterprise(state, scenario, firm, entry))?;
    Ok(entries.len())
}

fn open_enterprise(
    state: &mut State,
    scenario: &Scenario,
    firm: usize,
    entry: &opportunities::EntryPlan,
) -> Result<()> {
    let owner = entry.owner;
    let cash = state.get(Field::Cash, owner);
    let invested = cash / 2;
    state.set(Field::Cash, owner, cash - invested);
    state.set(Field::Cash, firm, invested);
    state.set_code(firm, entry.model);
    let usage = PropertyUse::for_site(state, firm);
    let work = u64::from(entry.crew * Plant::HANDICRAFT.building_work);
    let project = match &scenario.config().property {
        Some(property) => {
            state.set(
                Field::PropertyRegion,
                firm,
                AssignedRegion::from(property.region(entry.position)?).word(),
            );
            state.set_code(firm, usage);
            state.set(Field::RequestedPlots, firm, 1);
            state.set(Field::RequestedWork, firm, work);
            ProjectStatus::Requested
        }
        None => {
            state.set(Field::ConstructionRemaining, firm, work);
            ProjectStatus::Building
        }
    };
    state.set_code(firm, project);
    state.set(Field::WorkersPerPlot, firm, entry.crew.into());
    state.set(
        Field::ConstructionDaysRemaining,
        firm,
        usage.construction_days().into(),
    );
    state.set_code(firm, EnterpriseState::Forming);
    state.set(Field::EquipmentCondition, firm, 1000);
    state.set(Field::Wage, firm, scenario.config().wage.into());
    state.set(Field::Price, firm, entry.price);
    state.set(
        Field::Demand,
        firm,
        entry.recipe.technique.output_ticks.into(),
    );
    state.set(
        Field::InvestmentFirm,
        owner,
        AssignedRow::from(Some(firm)).word(),
    );
    state.set(Field::InvestmentGood, owner, 0);
    state.set_recipe(firm, entry.recipe);
    state.set(Field::MillSteamAccess, firm, entry.mill_steam_access);
    state.set(Field::FirstInputCost, firm, entry.first_cost);
    state.set(Field::SecondInputCost, firm, entry.second_cost);
    let units = storage::BuildingUnits::of(entry.crew, entry.crew.into());
    let daily_rent = scenario.config().rent.map_or(0, |rent| rent.firm_daily);
    state.set(Field::PremisesRent, firm, units.rent(daily_rent));
    state.set(Field::MaintenanceDays, firm, REPAIR_CYCLE_DAYS.into());
    if entry.model != EnterpriseModel::Producer {
        let coverage = 3;
        let stocked = u64::from(entry.recipe.technique.output_ticks)
            * (coverage + scenario.config().ring() as u64);
        state.set(Field::ReplacementCost, firm, entry.first_cost);
        state.set(Field::StockCoverage, firm, coverage);
        state.set(Field::RetailMargin, firm, entry.margin);
        state.set(
            Field::StorageSpace,
            firm,
            storage::Warehouse::stocking(entry.good, stocked).space_per_unit(units),
        );
    }
    state.retain_basic_recipe(firm);
    state.ownership.push(Ownership::new(Ownership {
        firm: state.actors.at(firm).identity,
        shares: vec![OwnershipShare {
            household: state.actors.at(owner).identity,
            units: SHARE_UNITS,
        }],
    })?);
    Ok(())
}

pub fn form_households(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
) -> Result<Vec<HouseholdFormation>> {
    let splits = requests
        .iter()
        .enumerate()
        .filter(|(_, request)| request.is(RequestKind::Household))
        .map(|(household, _)| household)
        .collect::<Vec<_>>();
    let before = state.actors.len();
    let rows = append_actors(
        state,
        scenario,
        splits.len(),
        "household identity capacity exhausted",
        |state, slot| Actor {
            identity: slot.identity,
            position: state.actors.at(splits[slot.offset]).position,
            kind: ActorKind::Household,
            owner: Row(before + slot.offset),
            capacity: 1,
            establishments: Establishments::NONE,
        },
    )?;
    rows.zip(splits)
        .map(|(household, parent)| split_household(state, scenario, requests, parent, household))
        .collect()
}

enumerated! {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum AdultCohort {
        Young,
        Older,
    }
}

impl AdultCohort {
    fn members(self) -> Field {
        match self {
            Self::Young => Field::YoungAdults,
            Self::Older => Field::OlderAdults,
        }
    }

    fn women(self) -> Field {
        match self {
            Self::Young => Field::FemaleYoungAdults,
            Self::Older => Field::FemaleOlderAdults,
        }
    }

    fn departing_mother(self, state: &State, parent: usize, retained: u64) -> u64 {
        u64::from(self == Self::Young && state.get(Field::RecoveringMothers, parent) > retained)
    }

    fn departing(state: &State, parent: usize) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|cohort| state.get(cohort.members(), parent) > 0)
    }

    fn move_member(self, state: &mut State, parent: usize, household: usize) {
        let members = self.members();
        let women = self.women();
        let female = u64::from(state.get(women, parent) * 2 >= state.get(members, parent));
        let retained = state.get(women, parent) - female;
        let mother = self.departing_mother(state, parent, retained);
        for (field, amount) in [
            (members, 1),
            (women, female),
            (Field::RecoveringMothers, mother),
        ] {
            state.set(field, parent, state.get(field, parent) - amount);
            state.set(field, household, amount);
        }
        state.set(Field::EligibleWorkers, household, 1);
        for field in [
            Field::CohortFamineExposure,
            Field::CohortColdExposure,
            Field::Fatigue,
        ] {
            state.set(field, household, state.get(field, parent));
        }
    }
}

fn split_household(
    state: &mut State,
    scenario: &Scenario,
    requests: &[RequestWord],
    parent: usize,
    household: usize,
) -> Result<HouseholdFormation> {
    let formation = HouseholdFormation {
        parent,
        household,
        person: PersonIdentity(state.get(Field::SplitPerson, parent)),
    };
    let living = state.get(Field::LivingMembers, parent);
    TransferableAssets::household().for_each(|column| {
        let assets = state.get(column, parent);
        let share = assets / living.max(2);
        state.set(column, parent, assets - share);
        state.set(column, household, share);
    });
    state.set(
        Field::ParentHousehold,
        household,
        state.actors.at(parent).identity.0,
    );
    state.set(Field::LivingMembers, household, 1);
    if let Some(cohort) = AdultCohort::departing(state, parent) {
        cohort.move_member(state, parent, household);
    }
    if requests[parent] == RequestWord::household(HouseholdSplit::SeparateOwner) {
        state.set(
            Field::InvestmentGood,
            household,
            state.get(Field::InvestmentGood, parent),
        );
        state.set(Field::InvestmentGood, parent, 0);
    }
    let remaining = living - 1;
    state.set(Field::LivingMembers, parent, remaining);
    state.set(
        Field::HousingAvailable,
        parent,
        state.get(Field::HousingAvailable, parent).min(remaining),
    );
    state.set(Field::Price, household, state.get(Field::Price, parent));
    state.set(
        Field::FoodPrice,
        household,
        state.get(Field::FoodPrice, parent),
    );
    state.set(Field::EquipmentCondition, household, 1000);
    state.set(Field::SplitPerson, parent, 0);
    if let Some(property) = &scenario.config().property {
        state.set(
            Field::PropertyRegion,
            household,
            AssignedRegion::from(property.region(state.actors.at(household).position)?).word(),
        );
        state.set_code(household, PropertyUse::Housing);
    }
    Ok(formation)
}
