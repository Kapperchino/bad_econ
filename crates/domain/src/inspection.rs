use super::codes::WordCode;
use super::{
    Actor, ActorKind, ActorRows, AssignedRow, Field, Good, HousingState, Identity, MillModel,
    PerGood, ProductionMethod, Row, Scenario, State, calendar, diagnostics, enterprise, industry,
    labor, landlords, property, railway, shifts::BusinessDay,
};
use anyhow::{Context, Result};
use serde::Serialize;

#[derive(Clone, Debug)]
pub struct InspectionRequest {
    identity: Identity,
}
impl InspectionRequest {
    pub fn find(identity: Identity, identities: &[Identity]) -> Option<Self> {
        identities.contains(&identity).then_some(Self { identity })
    }
    pub fn new(identity: Identity, scenario: &Scenario) -> Result<Self> {
        scenario
            .row_of(identity)
            .map(|_| Self { identity })
            .context("unknown actor identity")
    }
    pub fn row(&self, actors: &ActorRows) -> Result<Row> {
        actors
            .row_of(self.identity)
            .context("unknown actor identity")
    }

    pub fn identity(&self) -> Identity {
        self.identity
    }
}
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Inspection {
    pub railway_business: Option<railway::RailwayBusiness>,
    pub business_account: Option<diagnostics::BusinessAccount>,
    pub production_method: Option<ProductionMethod>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flour_mill: Option<super::food::FlourMill>,
    pub labor_minutes: u64,
    pub shift_minutes: u64,
    pub opening_minutes: u64,
    pub output_ticks: u64,
    pub actor: Actor,
    pub day: u64,
    pub weather: calendar::Weather,
    pub cash: u64,
    pub gross_income: u64,
    pub payroll_reserve: u64,
    pub income_tax: u64,
    pub employee_charges: u64,
    pub rent_collected: u64,
    pub rent_arrears: u64,
    pub landlord_identity: Option<Identity>,
    pub rental_business: Option<landlords::RentalBusiness>,
    pub housing_state: Option<HousingState>,
    pub rent_overdue_days: u64,
    pub inventory: PerGood<u64>,
    pub transit: u64,
    pub fatigue: u64,
    pub employer: Identity,
    pub contract_employer: Option<Identity>,
    pub job_days_remaining: u64,
    pub owner_identity: Identity,
    pub company_identity: Identity,
    pub company_sites: Vec<Identity>,
    pub workers_per_plot: u64,
    pub scale_bonus_per_mille: u32,
    pub available_minutes: u64,
    pub medical_officers: u64,
    pub medical_minutes: u64,
    pub medical_care: u64,
    pub public_pay: u64,
    pub living_members: u64,
    pub heating_need: u64,
    pub heating_served: u64,
    pub equipment_condition: u64,
    pub safety_provision: u64,
    pub enterprise_model: enterprise::EnterpriseModel,
    pub business_scale: Option<enterprise::BusinessScale>,
    pub enterprise_state: Option<enterprise::EnterpriseState>,
    pub construction_minutes_remaining: u64,
    pub construction_days_remaining: u64,
    pub property_region: property::AssignedRegion,
    pub occupied_plots: u64,
    pub reserved_plots: u64,
    pub subsistence_plots: u64,
    pub displaced_plots: u64,
    pub project_status: property::ProjectStatus,
    pub pending_capacity: u64,
    pub wage: u64,
    pub price: u64,
    pub planned_packets: u64,
    pub open_slots: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub labor: Option<labor::LaborInspection>,
}
impl Inspection {
    pub fn from_state(
        scenario: &Scenario,
        state: &State,
        request: &InspectionRequest,
    ) -> Result<Self> {
        let Row(index) = request.row(&state.actors)?;
        Self::from_fields(
            scenario,
            state,
            state.day,
            state.actors.at(index),
            |field| state.get(field, index),
        )
    }

    pub fn from_fields(
        scenario: &Scenario,
        state: &State,
        day: u64,
        actor: Actor,
        value: impl Fn(Field) -> u64,
    ) -> Result<Self> {
        let assigned = |field| AssignedRow::from(value(field));
        let contract_employer = state.actors.assigned_identity(assigned(Field::Job));
        let enterprise_model = enterprise::EnterpriseModel::try_from(value(Field::EnterpriseModel))
            .unwrap_or_default();
        let production_method = ProductionMethod::optional(value(Field::ActiveMethod))?;
        let flour_mill = match (enterprise_model, actor.kind, scenario.config().mill_model()) {
            (
                enterprise::EnterpriseModel::Producer,
                ActorKind::Firm(Good::Flour),
                MillModel::Historical,
            ) => Some(super::food::FlourMill::installed(
                value(Field::WorkersPerPlot) as u32,
                production_method,
            )),
            _ => None,
        };
        Ok(Inspection {
            railway_business: (actor.kind == ActorKind::Firm(Good::Railway)).then(|| {
                railway::RailwayBusiness {
                    built_segments: value(Field::RailBuilt),
                    operating_segments: value(Field::RailOperating),
                    daily_receipts: value(Field::RailRevenue),
                    daily_capacity: value(Field::RailCapacity),
                    scheduled_units: value(Field::FinishedToday),
                    carried_units: value(Field::Sales),
                    available_units: value(Field::Railway),
                }
            }),
            business_account: actor
                .kind
                .is_firm()
                .then(|| diagnostics::BusinessAccount::read(&value)),
            production_method,
            flour_mill,
            labor_minutes: value(Field::LaborMinutes),
            shift_minutes: BusinessDay::new(
                value(Field::OpeningMinutes),
                value(Field::LaborMinutes),
                state.legislation.workday().into(),
            )
            .shift(value(Field::LaborMinutes)),
            opening_minutes: value(Field::OpeningMinutes),
            output_ticks: value(Field::OutputTicks),
            day,
            weather: scenario.weather(day),
            cash: value(Field::Cash),
            gross_income: value(Field::GrossIncome),
            payroll_reserve: value(Field::PayrollReserve),
            income_tax: value(Field::TaxTreasury),
            employee_charges: value(Field::ChargeTreasury),
            rent_collected: value(Field::RentTreasury),
            rent_arrears: value(Field::RentArrears),
            landlord_identity: state.actors.assigned_identity(assigned(Field::Landlord)),
            rental_business: (actor.kind == ActorKind::Firm(Good::Housing)).then(|| {
                landlords::RentalBusiness {
                    homes: value(Field::OccupiedPlots) * value(Field::OutputTicks),
                    income: value(Field::RentalIncome),
                }
            }),
            housing_state: match actor.kind {
                ActorKind::Household => Some(HousingState::try_from(value(Field::HousingStatus))?),
                ActorKind::Firm(_) => None,
            },
            rent_overdue_days: value(Field::RentOverdueDays),
            inventory: PerGood::from_fn(|good| value(Field::inventory(good))),
            transit: value(Field::Transit),
            fatigue: value(Field::Fatigue),
            job_days_remaining: value(Field::JobDaysRemaining),
            contract_employer,
            employer: state
                .actors
                .assigned_identity(assigned(Field::Employer))
                .or(contract_employer)
                .unwrap_or_default(),
            owner_identity: state.actors.at(actor.owner.0).identity,
            available_minutes: value(Field::Time),
            medical_officers: value(Field::MedicalOfficers),
            medical_minutes: value(Field::MedicalMinutes),
            medical_care: value(Field::MedicalCare),
            public_pay: value(Field::PublicPay),
            living_members: value(Field::LivingMembers),
            heating_need: value(Field::HeatingNeed),
            heating_served: value(Field::HeatingServed),
            equipment_condition: value(Field::EquipmentCondition),
            safety_provision: value(Field::SafetyProvision),
            business_scale: actor.kind.is_firm().then(|| {
                enterprise::BusinessScale::for_model(
                    &actor,
                    enterprise_model,
                    value(Field::OccupiedPlots) * value(Field::OutputTicks),
                )
            }),
            enterprise_model,
            enterprise_state: match actor.kind {
                ActorKind::Household => None,
                ActorKind::Firm(_) => Some(enterprise::EnterpriseState::try_from(value(
                    Field::EnterpriseStatus,
                ))?),
            },
            company_identity: match actor.kind {
                ActorKind::Household => Identity::default(),
                ActorKind::Firm(_) => state.company_identity(actor.identity),
            },
            company_sites: match actor.kind {
                ActorKind::Household => Vec::new(),
                ActorKind::Firm(_) => state.company_sites(actor.identity),
            },
            workers_per_plot: value(Field::WorkersPerPlot),
            scale_bonus_per_mille: match (actor.kind, flour_mill) {
                (ActorKind::Household, _) | (_, Some(_)) => 0,
                _ => industry::ProductionScale::bonus_per_mille(value(Field::OccupiedPlots)),
            },
            construction_minutes_remaining: value(Field::ConstructionRemaining),
            construction_days_remaining: value(Field::ConstructionDaysRemaining),
            property_region: value(Field::PropertyRegion).into(),
            occupied_plots: value(Field::OccupiedPlots),
            reserved_plots: value(Field::ReservedPlots),
            subsistence_plots: value(Field::LandPlots),
            displaced_plots: value(Field::DisplacedPlots),
            project_status: property::ProjectStatus::try_from(value(Field::ProjectStatus))?,
            pending_capacity: value(Field::PendingCapacity),
            wage: value(Field::Wage),
            price: value(Field::Price),
            planned_packets: value(Field::Plan),
            open_slots: value(Field::Slots),
            labor: scenario
                .config()
                .labor
                .map(|_| labor::LaborInspection::read(actor.kind, &value))
                .transpose()?,
            actor,
        })
    }
}
