use super::codes::StateCode;
use super::company::Company;
use super::{
    ActorRows, AssignedRow, Good, Identity, PerGood, StateValues, company, demography, enterprise,
    industry, research,
};
use crate::{
    arithmetic::{accumulate, add, hex, mul},
    ledger::Coordinate,
    shifts::{BusinessDay, Trade},
};
use anyhow::Context;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const STATE_HASH_VERSION: &str = "bad-econ/state/CubekV2/v60";
pub const USED_FIELDS: usize = Field::JoinsGroup as usize + 1;
pub const TRANSIT_FIELDS: usize = USED_FIELDS + Good::COUNT;
pub const CONSUMPTION_FIELDS: usize = TRANSIT_FIELDS + Good::COUNT;
pub const PRODUCTION_FIELDS: usize = CONSUMPTION_FIELDS + Good::COUNT;
enumerated! {
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetailAccount {
    Quote,
    Cost,
    Demand,
    Orders,
    Sold,
    SoldFinal,
    Rival,
    Position,
    Earmarked,
}
}

impl RetailAccount {
    pub const FIELDS: usize = Self::ALL.len() * Good::COUNT + RetailHistory::ALL.len();
}

enumerated! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetailHistory {
    PriorSales,
    PriorUnfilled,
}
}

impl RetailHistory {
    pub const fn offset(self) -> usize {
        Self::ALL.len() - self as usize
    }
}

enumerated! {
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommercialAccount {
    BrokerageUnits,
    Commission,
}
}

impl CommercialAccount {
    pub const FIELDS: usize = Self::ALL.len();
}

pub const BASE_FIELDS: usize = PRODUCTION_FIELDS + Good::COUNT;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GoodAccount {
    Inventory,
    Used,
    Transit,
    Consumption,
    HouseholdOutput,
}

impl GoodAccount {
    pub const fn column(self, good: Good) -> StateColumn {
        match self {
            Self::Inventory => StateColumn::Inventory(good),
            Self::Used => StateColumn::Used(good),
            Self::Transit => StateColumn::Transit(good),
            Self::Consumption => StateColumn::Consumption(good),
            Self::HouseholdOutput => StateColumn::HouseholdOutput(good),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateColumn {
    Inventory(Good),
    Used(Good),
    Transit(Good),
    Consumption(Good),
    HouseholdOutput(Good),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutColumn {
    Shipment { good: Good, slot: usize },
    Cartage { good: Good, days: usize },
    Retail { account: RetailAccount, good: Good },
    Commercial(CommercialAccount),
    RailCapacity(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnIndex(usize);

impl ColumnIndex {
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<Field> for ColumnIndex {
    fn from(field: Field) -> Self {
        Self(field as usize)
    }
}

impl From<StateColumn> for ColumnIndex {
    fn from(column: StateColumn) -> Self {
        Self(column.index())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateLayout {
    ring: usize,
    fields: usize,
}

impl StateLayout {
    pub const fn ring_end_for(ring: usize) -> usize {
        BASE_FIELDS + 2 * ring * Good::COUNT
    }

    pub(super) const fn new(ring: usize, tail: usize) -> Self {
        Self {
            ring,
            fields: Self::ring_end_for(ring) + tail + RetailAccount::FIELDS,
        }
    }

    pub const fn ring(self) -> usize {
        self.ring
    }

    pub const fn fields(self) -> usize {
        self.fields
    }

    pub const fn ring_end(self) -> usize {
        Self::ring_end_for(self.ring)
    }

    pub const fn column(self, column: LayoutColumn) -> ColumnIndex {
        ColumnIndex(match column {
            LayoutColumn::Shipment { good, slot } => BASE_FIELDS + good.index() * self.ring + slot,
            LayoutColumn::Cartage { good, days } => {
                BASE_FIELDS + (Good::COUNT + good.index()) * self.ring + days
            }
            LayoutColumn::Retail { account, good } => {
                self.fields - RetailAccount::FIELDS + account as usize * Good::COUNT + good.index()
            }
            LayoutColumn::Commercial(account) => {
                self.fields - RetailAccount::FIELDS - CommercialAccount::FIELDS + account as usize
            }
            LayoutColumn::RailCapacity(offset) => self.ring_end() + offset,
        })
    }
}

impl StateColumn {
    pub const fn index(self) -> usize {
        let (first, good) = match self {
            Self::Inventory(good) => (Field::Grain as usize, good),
            Self::Used(good) => (USED_FIELDS, good),
            Self::Transit(good) => (TRANSIT_FIELDS, good),
            Self::Consumption(good) => (CONSUMPTION_FIELDS, good),
            Self::HouseholdOutput(good) => (PRODUCTION_FIELDS, good),
        };
        first + good.index()
    }
}

enumerated! {
#[repr(u32)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum Field {
    Cash,
    Grain,
    Flour,
    Bread,
    Iron,
    Coal,
    Steel,
    Flax,
    Linen,
    Cloth,
    #[serde(alias = "Coats")]
    Clothes,
    Wood,
    Tools,
    Furniture,
    Cotton,
    Dye,
    Glass,
    Construction,
    Housing,
    Locomotives,
    Railway,
    LuxuryClothes,
    LuxuryFurniture,
    Fodder,
    Escrow,
    Slots,
    Wage,
    Price,
    Demand,
    Pipeline,
    Time,
    Fatigue,
    Employer,
    Due,
    Employed,
    Transit,
    Sales,
    Unfilled,
    Produced,
    Used,
    Consumed,
    Shortage,
    Plan,
    Purchased,
    Hours,
    GrossIncome,
    PayrollReserve,
    TaxTreasury,
    ChargeTreasury,
    ResearchMinutes,
    LaborMinutes,
    FirstInputTicks,
    SecondInputTicks,
    OutputTicks,
    FirstInput,
    SecondInput,
    BatchCrew,
    ActiveMethod,
    BatchWork,
    FoodNeed,
    FoodFraction,
    LivingMembers,
    Worker,
    EquipmentCondition,
    SafetyProvision,
    HomeMinutes,
    LandPlots,
    CropWork,
    HarvestYear,
    EnterpriseStatus,
    InvestmentGood,
    InvestmentFirm,
    ConstructionRemaining,
    IdleDays,
    InstalledCapital,
    PlantMethod,
    InstalledTools,
    EnterpriseModel,
    StockCoverage,
    RetailMargin,
    ReplacementCost,
    RetailOpen,
    SplitPerson,
    MoveTarget,
    MoveDue,
    MoveX,
    MoveY,
    ParentHousehold,
    EstateSettled,
    BasicLaborMinutes,
    BasicFirstInputTicks,
    BasicSecondInputTicks,
    BasicOutputTicks,
    BasicFirstInput,
    BasicSecondInput,
    BasicBatchCrew,
    FoodAccess,
    HomeTime,
    FirstInputCost,
    SecondInputCost,
    OperatingReserve,
    HouseholdBudget,
    EquityInvested,
    PreviousX,
    PreviousY,
    PendingCapacity,
    Job,
    RentTreasury,
    RentArrears,
    PropertyRegion,
    PropertyUse,
    OccupiedPlots,
    RequestedPlots,
    RequestedWork,
    ReservedPlots,
    DisplacedPlots,
    ProjectStatus,
    HousingStatus,
    RentOverdueDays,
    WorkersPerPlot,
    UnscaledProduced,
    ScaleRemainder,
    RentPending,
    Landlord,
    RentalIncome,
    HousingAvailable,
    MaintenanceDays,
    BusinessOpeningCash,
    BusinessClosingCash,
    BusinessOpeningRent,
    BusinessRevenue,
    RailBuilt,
    RailOperating,
    FreightEscrow,
    RailRevenue,
    RailCapacity,
    HeatingNeed,
    HeatingServed,
    NutritionNeed,
    Miller,
    BakingRemainder,
    FarmHectares,
    HarvestedThisYear,
    OpeningGrossIncome,
    PriceQuote,
    IncomeForecast,
    FoodPrice,
    JobDaysRemaining,
    EligibleWorkers,
    CohortDelegate,
    Infants,
    Children,
    YoungAdults,
    OlderAdults,
    Seniors,
    CohortBirths,
    BackgroundDeaths,
    OccupationalDeaths,
    FamineDeaths,
    ColdDeaths,
    ViolentDeaths,
    CohortFamineExposure,
    CohortColdExposure,
    FemaleInfants,
    FemaleChildren,
    FemaleYoungAdults,
    FemaleOlderAdults,
    FemaleSeniors,
    RecoveringMothers,
    GrainReserve,
    GrainQuote,
    GrainSales,
    ExpectedGrainSales,
    RoadFreight,
    CartageMinutes,
    CartageIncome,
    CartagePayable,
    CrewMinutes,
    MaintenanceWork,
    ConstructionDaysRemaining,
    GrainReviewEarnings,
    GrainReviewMinutes,
    GrainReviewSales,
    PrimaryRetailUnfilled,
    UncappedWage,
    FinishedToday,
    DeliveryEscrow,
    OutboundFreight,
    MillSteamAccess,
    BreadShop,
    StorageSpace,
    StorageWanted,
    PremisesRent,
    ForeignCredit,
    ForeignOrders,
    ForeignPrice,
    PoorRate,
    PoorRelief,
    PublicFunds,
    PublicRevenue,
    MedicalCare,
    MedicalOfficers,
    MedicalMinutes,
    PublicPay,
    PublicWages,
    PublicClaims,
    BatchesFinished,
    OpeningMinutes,
    UnionStanding,
    Grievance,
    MarkedWorkers,
    Dispute,
    DisputeDays,
    AgreedWage,
    EmployerTactic,
    Workforce,
    UnionMembers,
    StruckFirms,
    StruckMembers,
    AgreedFirms,
    BeatenFirms,
    UnionClustering,
    StrikeFund,
    Intimidation,
    Notoriety,
    PartingWorkers,
    PartingReason,
    SplitsFrom,
    JoinsGroup,
}
}

impl Field {
    pub const fn inventory(good: Good) -> Self {
        match good {
            Good::Grain => Self::Grain,
            Good::Flour => Self::Flour,
            Good::Bread => Self::Bread,
            Good::Iron => Self::Iron,
            Good::Coal => Self::Coal,
            Good::Steel => Self::Steel,
            Good::Flax => Self::Flax,
            Good::Linen => Self::Linen,
            Good::Cloth => Self::Cloth,
            Good::Clothes => Self::Clothes,
            Good::Wood => Self::Wood,
            Good::Tools => Self::Tools,
            Good::Furniture => Self::Furniture,
            Good::Cotton => Self::Cotton,
            Good::Dye => Self::Dye,
            Good::Glass => Self::Glass,
            Good::Construction => Self::Construction,
            Good::Housing => Self::Housing,
            Good::Locomotives => Self::Locomotives,
            Good::Railway => Self::Railway,
            Good::LuxuryClothes => Self::LuxuryClothes,
            Good::LuxuryFurniture => Self::LuxuryFurniture,
            Good::Fodder => Self::Fodder,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NextIdentity(u64);

impl NextIdentity {
    pub fn after(last: u64) -> Option<Self> {
        last.checked_add(1).map(Self)
    }

    pub fn advanced(self, count: usize) -> Option<Self> {
        self.0.checked_add(count as u64).map(Self)
    }

    pub fn actor(self) -> Identity {
        Identity(self.0)
    }

    pub fn person(self) -> demography::PersonIdentity {
        demography::PersonIdentity(self.0)
    }

    pub fn actors_until(self, end: Self) -> impl Iterator<Item = Identity> {
        (self.0..end.0).map(Identity)
    }

    pub fn word(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct OccupiedGround {
    pub cell: u32,
    pub rows: u32,
}

impl OccupiedGround {
    pub fn tile(map_size: u32) -> u32 {
        map_size.div_ceil(1024).max(16)
    }
}

pub struct GroundSurvey {
    tile: u32,
    side: u32,
    counts: Vec<u32>,
}

impl GroundSurvey {
    pub fn new(map_size: u32) -> Self {
        let tile = OccupiedGround::tile(map_size);
        let side = map_size.div_ceil(tile);
        Self {
            tile,
            side,
            counts: vec![0; (side * side) as usize],
        }
    }

    pub fn record(&mut self, position: crate::Position, weight: u32) {
        let cell = position.y / self.tile * self.side + position.x / self.tile;
        let count = &mut self.counts[cell as usize];
        *count = count.saturating_add(weight);
    }

    pub fn occupied(self) -> Vec<OccupiedGround> {
        self.counts
            .into_iter()
            .zip(0..)
            .filter(|&(rows, _)| rows > 0)
            .map(|(rows, cell)| OccupiedGround { cell, rows })
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct State {
    pub day: u64,
    pub next_identity: NextIdentity,
    pub actors: ActorRows,
    pub values: StateValues,
    pub initial_cash: u64,
    pub initial_goods: PerGood<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub research: Option<research::ResearchSnapshot>,
    pub people: Vec<demography::Person>,
    pub initial_population: u64,
    pub ownership: Vec<enterprise::Ownership>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub companies: Vec<company::Company>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub commercial_history: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chapters: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub purses: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crews: Vec<u32>,
    #[serde(default, skip_serializing_if = "super::ShopDiscovery::is_complete")]
    pub shop_discovery: super::ShopDiscovery,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ground: Vec<OccupiedGround>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub news: Vec<u32>,
    #[serde(default, skip_serializing_if = "super::Legislation::is_customary")]
    pub legislation: super::Legislation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bill: Option<super::Legislation>,
}
impl State {
    pub(super) fn retire_construction_stock(
        &mut self,
        layout: StateLayout,
        wage: u32,
        carting: super::railway::Carting,
    ) -> anyhow::Result<()> {
        let count = self.actors.len();
        for actor in 0..count {
            let stock = self.get(Field::Construction, actor);
            let transit = self.get(StateColumn::Transit(Good::Construction), actor);
            if stock > 0 || transit > 0 {
                let mut road = 0;
                let mut payable = 0;
                for slot in 0..layout.ring() {
                    let good = Good::Construction;
                    let shipment = layout.column(LayoutColumn::Shipment { good, slot });
                    let cartage = layout.column(LayoutColumn::Cartage { good, days: slot });
                    let waiting = self.get(cartage, actor);
                    self.set(shipment, actor, 0);
                    self.set(cartage, actor, 0);
                    accumulate(&mut road, waiting)?;
                    accumulate(
                        &mut payable,
                        mul(waiting, carting.fare(wage, good, slot as u32))?,
                    )?;
                }
                self.set(Field::Construction, actor, 0);
                self.set(StateColumn::Transit(Good::Construction), actor, 0);
                for (total, retired, shortfall) in [
                    (
                        Field::Transit,
                        transit,
                        "legacy construction transit exceeds all transit",
                    ),
                    (
                        Field::RoadFreight,
                        road,
                        "legacy construction cartage exceeds all road freight",
                    ),
                    (
                        Field::CartagePayable,
                        payable,
                        "legacy construction cartage fees exceed total fees",
                    ),
                ] {
                    let remaining = self.get(total, actor).checked_sub(retired);
                    self.set(total, actor, remaining.context(shortfall)?);
                }
                let expired = StateColumn::Consumption(Good::Construction);
                self.set(
                    expired,
                    actor,
                    add(self.get(expired, actor), add(stock, transit)?)?,
                );
            }
        }
        Ok(())
    }

    pub fn retain_basic_recipe(&mut self, actor: usize) {
        for (basic, current) in [
            (Field::BasicLaborMinutes, Field::LaborMinutes),
            (Field::BasicFirstInputTicks, Field::FirstInputTicks),
            (Field::BasicSecondInputTicks, Field::SecondInputTicks),
            (Field::BasicOutputTicks, Field::OutputTicks),
            (Field::BasicFirstInput, Field::FirstInput),
            (Field::BasicSecondInput, Field::SecondInput),
            (Field::BasicBatchCrew, Field::BatchCrew),
        ] {
            self.set(basic, actor, self.get(current, actor));
        }
        let trade = Trade::of(
            self.actors.at(actor).kind,
            super::enterprise::EnterpriseModel::at(self, actor),
        );
        self.set(
            Field::OpeningMinutes,
            actor,
            trade.map_or(0, |trade| trade.opening_minutes().into()),
        );
    }

    pub fn shift_minutes(&self, firm: usize) -> u64 {
        self.business_day(firm)
            .shift(self.get(Field::LaborMinutes, firm))
    }

    pub fn business_day(&self, firm: usize) -> BusinessDay {
        BusinessDay::new(
            self.get(Field::OpeningMinutes, firm),
            self.get(Field::LaborMinutes, firm),
            self.legislation.workday().into(),
        )
    }
    pub fn set_recipe(&mut self, actor: usize, recipe: industry::Recipe) {
        for (field, value) in recipe.columns() {
            self.set(field, actor, value);
        }
    }

    pub fn shipment_coordinate(
        &self,
        good: Good,
        slot: usize,
        layout: StateLayout,
        actor: usize,
    ) -> Coordinate {
        self.coordinate(layout.column(LayoutColumn::Shipment { good, slot }), actor)
    }
    pub fn cartage_coordinate(
        &self,
        good: Good,
        days: usize,
        layout: StateLayout,
        actor: usize,
    ) -> Coordinate {
        self.coordinate(layout.column(LayoutColumn::Cartage { good, days }), actor)
    }
    #[inline]
    pub fn position(&self, column: impl Into<ColumnIndex>, actor: usize) -> usize {
        column.into().get() * self.actors.len() + actor
    }
    pub fn coordinate(&self, column: impl Into<ColumnIndex>, actor: usize) -> Coordinate {
        Coordinate(self.position(column, actor) as u32)
    }
    #[inline]
    pub fn get(&self, column: impl Into<ColumnIndex>, actor: usize) -> u64 {
        self.values.at(self.position(column, actor))
    }
    #[inline]
    pub fn set(&mut self, column: impl Into<ColumnIndex>, actor: usize, value: u64) {
        let position = self.position(column, actor);
        self.values.set(position, value);
    }
    pub fn code<E: StateCode>(&self, actor: usize) -> anyhow::Result<E> {
        E::decode_wide(self.get(E::FIELD, actor))
    }
    pub fn set_code<E: StateCode>(&mut self, actor: usize, code: E) {
        self.set(E::FIELD, actor, u64::from(code.word()));
    }
    pub fn assigned(&self, field: Field, actor: usize) -> AssignedRow {
        AssignedRow::from(self.get(field, actor))
    }
    pub(super) fn assign(&mut self, field: Field, actor: usize, row: usize) {
        self.set(field, actor, AssignedRow::from(Some(row)).word());
    }
    pub fn digest(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(STATE_HASH_VERSION.as_bytes());
        hash.update([0]);
        hash.update(self.day.to_le_bytes());
        hash.update(self.shop_discovery.per_mille().to_le_bytes());
        hash.update(self.next_identity.word().to_le_bytes());
        hash.update(self.initial_cash.to_le_bytes());
        hash.update(self.initial_population.to_le_bytes());
        self.initial_goods
            .values()
            .for_each(|value| hash.update(value.to_le_bytes()));
        hash.update((self.actors.len() as u64).to_le_bytes());
        self.actors.iter().for_each(|actor| {
            hash.update(actor.identity.0.to_le_bytes());
            hash.update(actor.position.x.to_le_bytes());
            hash.update(actor.position.y.to_le_bytes());
            hash.update(u32::from(actor.kind).to_le_bytes());
            hash.update(actor.owner.word().to_le_bytes());
            hash.update(actor.capacity.to_le_bytes());
            hash.update(actor.establishments.open.to_le_bytes());
            hash.update(actor.establishments.closed.to_le_bytes());
        });
        hash.update(serde_json::to_vec(&self.ownership).expect("serializable ownership registry"));
        hash.update(serde_json::to_vec(&self.companies).expect("serializable company registry"));
        hash.update(serde_json::to_vec(&self.people).expect("serializable person registry"));
        hash.update((self.values.len() as u64).to_le_bytes());
        self.values
            .runs()
            .for_each(|run| hash.update(bytemuck::cast_slice(&run)));
        std::iter::once(self.legislation)
            .chain(self.bill)
            .flat_map(|law| law.settings())
            .for_each(|setting| hash.update(setting.to_le_bytes()));
        if !self.ground.is_empty() {
            hash.update((self.ground.len() as u64).to_le_bytes());
            self.ground.iter().for_each(|place| {
                hash.update(place.cell.to_le_bytes());
                hash.update(place.rows.to_le_bytes());
            });
        }
        [
            &self.commercial_history,
            &self.news,
            &self.chapters,
            &self.purses,
            &self.crews,
        ]
        .into_iter()
        .filter(|words| !words.is_empty())
        .for_each(|words| {
            hash.update((words.len() as u64).to_le_bytes());
            words
                .iter()
                .for_each(|word| hash.update(word.to_le_bytes()));
        });
        match &self.research {
            None => hash.update([0]),
            Some(research) => {
                hash.update([1]);
                for text in [
                    &research.profile,
                    &research.table_hash,
                    &research.configuration_hash,
                ] {
                    hash.update((text.len() as u64).to_le_bytes());
                    hash.update(text.as_bytes());
                }
                hash.update((research.words.len() as u64).to_le_bytes());
                research
                    .words
                    .iter()
                    .for_each(|word| hash.update(word.to_le_bytes()));
                research
                    .summary
                    .consumed
                    .values()
                    .chain([
                        &research.summary.attempts,
                        &research.summary.discoveries,
                        &research.summary.remaining_service,
                        &research.summary.natural_stock,
                        &research.summary.striking,
                    ])
                    .for_each(|value| hash.update(value.to_le_bytes()));
            }
        }
        hex(&hash.finalize())
    }

    pub fn company_founders(&self) -> BTreeMap<Identity, Identity> {
        self.companies
            .iter()
            .flat_map(|company| company.sites.iter().map(|&id| (id, company.identity)))
            .collect()
    }

    pub fn company(&self, site: Identity) -> Option<&Company> {
        self.companies
            .iter()
            .find(|company| company.sites.contains(&site))
    }

    pub fn company_identity(&self, site: Identity) -> Identity {
        self.company(site).map_or(site, |company| company.identity)
    }

    pub fn company_sites(&self, site: Identity) -> Vec<Identity> {
        self.company(site)
            .map_or_else(|| vec![site], |company| company.sites.clone())
    }
}
