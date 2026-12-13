use super::codes::StateCode;
use super::company::Company;
use super::{
    ActorRows, AssignedRow, Good, Identity, PerGood, company, demography, enterprise, industry,
    research,
};
use crate::{
    arithmetic::{add, hex, mul},
    ledger::Coordinate,
};
use anyhow::Context;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const STATE_HASH_VERSION: &str = "bad-econ/state/CubekV2/v51";
pub const USED_FIELDS: usize = Field::RivalFreight as usize + 1;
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
    ReplacementExpense,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TradingRelationship {
    pub supplier: Identity,
    pub buyer: Identity,
    pub good: Good,
    pub last_trade: u32,
    pub trade_volume: u64,
    pub reliability_per_mille: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct BrokerageAccount {
    pub units: u64,
    pub commission: u64,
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
    pub const fn first_column(self) -> usize {
        match self {
            Self::Inventory => Field::Grain as usize,
            Self::Used => USED_FIELDS,
            Self::Transit => TRANSIT_FIELDS,
            Self::Consumption => CONSUMPTION_FIELDS,
            Self::HouseholdOutput => PRODUCTION_FIELDS,
        }
    }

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
    Field(Field),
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
        match self {
            Self::Field(field) => field as usize,
            Self::Inventory(good) => GoodAccount::Inventory.first_column() + good.index(),
            Self::Used(good) => GoodAccount::Used.first_column() + good.index(),
            Self::Transit(good) => GoodAccount::Transit.first_column() + good.index(),
            Self::Consumption(good) => GoodAccount::Consumption.first_column() + good.index(),
            Self::HouseholdOutput(good) => {
                GoodAccount::HouseholdOutput.first_column() + good.index()
            }
        }
    }
}

impl From<Field> for StateColumn {
    fn from(field: Field) -> Self {
        Self::Field(field)
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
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
    InputTicks,
    OutputTicks,
    FirstInput,
    SecondInput,
    ActiveMethod,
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
    BasicInputTicks,
    BasicOutputTicks,
    BasicFirstInput,
    BasicSecondInput,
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
    MillingRemainder,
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
    RivalFreight,
}
impl Field {
    pub fn inventory(good: Good) -> Self {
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

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct State {
    pub day: u64,
    pub next_identity: NextIdentity,
    pub actors: ActorRows,
    pub values: Vec<u64>,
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
    #[serde(default, skip_serializing_if = "super::ShopDiscovery::is_complete")]
    pub shop_discovery: super::ShopDiscovery,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ground: Vec<OccupiedGround>,
}
impl State {
    pub(super) fn retire_construction_stock(
        &mut self,
        layout: StateLayout,
        wage: u32,
    ) -> anyhow::Result<()> {
        let count = self.actors.len();
        let rate = u64::from(wage * super::railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY);
        for actor in 0..count {
            let stock = self.get(Field::Construction, actor);
            let transit = self.get(StateColumn::Transit(Good::Construction), actor);
            if stock > 0 || transit > 0 {
                let mut road = 0;
                let mut payable = 0;
                for slot in 0..layout.ring() {
                    let delivery =
                        self.shipment_coordinate(Good::Construction, slot, layout, actor);
                    self.values[delivery.0 as usize] = 0;
                    let cartage = self.cartage_coordinate(Good::Construction, slot, layout, actor);
                    let waiting = std::mem::take(&mut self.values[cartage.0 as usize]);
                    road = add(road, waiting)?;
                    payable = add(payable, mul(waiting, slot as u64 * rate)?)?;
                }
                self.set(Field::Construction, actor, 0);
                self.set(StateColumn::Transit(Good::Construction), actor, 0);
                self.set(
                    Field::Transit,
                    actor,
                    self.get(Field::Transit, actor)
                        .checked_sub(transit)
                        .context("legacy construction transit exceeds all transit")?,
                );
                self.set(
                    Field::RoadFreight,
                    actor,
                    self.get(Field::RoadFreight, actor)
                        .checked_sub(road)
                        .context("legacy construction cartage exceeds all road freight")?,
                );
                self.set(
                    Field::CartagePayable,
                    actor,
                    self.get(Field::CartagePayable, actor)
                        .checked_sub(payable)
                        .context("legacy construction cartage fees exceed total fees")?,
                );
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

    pub fn brokerage(&self, scenario: &super::Scenario, broker: usize) -> Option<BrokerageAccount> {
        let layout = self.commercial_layout(scenario, broker)?;
        let account = |account| self.get(layout.column(LayoutColumn::Commercial(account)), broker);
        Some(BrokerageAccount {
            units: account(CommercialAccount::BrokerageUnits),
            commission: account(CommercialAccount::Commission),
        })
    }

    pub fn trading_relationship(
        &self,
        scenario: &super::Scenario,
        buyer: usize,
        good: Good,
    ) -> Option<TradingRelationship> {
        self.trading_relationships(scenario, buyer, good)
            .into_iter()
            .max_by_key(|r| (r.trade_volume, r.last_trade, std::cmp::Reverse(r.supplier)))
    }

    pub fn trading_relationships(
        &self,
        scenario: &super::Scenario,
        buyer: usize,
        good: Good,
    ) -> Vec<TradingRelationship> {
        use super::commerce::*;
        buyer
            .checked_sub(scenario.population_rows())
            .and_then(|firm| {
                self.commercial_history
                    .get(firm * PORTFOLIO_WORDS..(firm + 1) * PORTFOLIO_WORDS)
            })
            .into_iter()
            .flat_map(|row| {
                row[PORTFOLIO_HEADER..TURNOVER]
                    .chunks_exact(RELATIONSHIP_WORDS)
                    .map(move |slot| (row, slot))
            })
            .filter_map(|(row, slot)| {
                let age = self.day.checked_sub(u64::from(slot[2]))?;
                let days = u64::from(enterprise::CommercialNetworks::RELATIONSHIP_DAYS);
                let supplier = slot[1] as usize;
                let personal = match (row[FAILED_GOOD] == good as u32, row[FAILED_PEER] == slot[1])
                {
                    (true, true) => row[FAILED_DAY],
                    _ => 0,
                };
                let published = supplier
                    .checked_sub(scenario.population_rows())
                    .and_then(|firm| {
                        self.commercial_history
                            .get(firm * PORTFOLIO_WORDS + SUPPLY_SHORTFALLS + good.index())
                    })
                    .copied()
                    .unwrap_or(0);
                let recovery = personal
                    .max(published)
                    .checked_sub(1)
                    .and_then(|date| self.day.checked_sub(u64::from(date)))
                    .unwrap_or(u64::from(RECOVERY_DAYS))
                    .min(u64::from(RECOVERY_DAYS));
                let volume = u64::from(slot[3]) | (u64::from(slot[4]) << 32);
                (slot[0] == good as u32
                    && supplier < self.actors.len()
                    && supplier != buyer
                    && age < days
                    && volume > 0)
                    .then(|| TradingRelationship {
                        supplier: self.actors.at(supplier).identity,
                        buyer: self.actors.at(buyer).identity,
                        good,
                        last_trade: slot[2],
                        trade_volume: ((volume as u128 * u128::from(days - age)) / u128::from(days))
                            as u64,
                        reliability_per_mille: (1000 * (days - age) * recovery
                            / (days * u64::from(RECOVERY_DAYS)))
                            as u32,
                    })
            })
            .collect()
    }

    fn commercial_layout(&self, scenario: &super::Scenario, actor: usize) -> Option<StateLayout> {
        match (
            scenario.config().commercial_networks,
            actor < self.actors.len(),
        ) {
            (enterprise::CommercialNetworks::Enabled, true) if self.actors.is_firm(actor) => {
                Some(scenario.layout())
            }
            _ => None,
        }
    }

    pub fn retain_basic_recipe(&mut self, actor: usize) {
        for (basic, current) in [
            (Field::BasicLaborMinutes, Field::LaborMinutes),
            (Field::BasicInputTicks, Field::InputTicks),
            (Field::BasicOutputTicks, Field::OutputTicks),
            (Field::BasicFirstInput, Field::FirstInput),
            (Field::BasicSecondInput, Field::SecondInput),
        ] {
            self.set(basic, actor, self.get(current, actor));
        }
    }
    pub fn set_recipe(&mut self, actor: usize, recipe: industry::Recipe) {
        self.set(
            Field::LaborMinutes,
            actor,
            recipe.technique.labor_minutes.into(),
        );
        self.set(
            Field::InputTicks,
            actor,
            recipe.technique.input_ticks.into(),
        );
        self.set(
            Field::OutputTicks,
            actor,
            recipe.technique.output_ticks.into(),
        );
        self.set(
            Field::FirstInput,
            actor,
            recipe.inputs[0].map_or(0, |good| good as u64),
        );
        self.set(
            Field::SecondInput,
            actor,
            recipe.inputs[1].map_or(0, |good| good as u64),
        );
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
        self.values[self.position(column, actor)]
    }
    #[inline]
    pub fn set(&mut self, column: impl Into<ColumnIndex>, actor: usize, value: u64) {
        let position = self.position(column, actor);
        self.values[position] = value;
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
        });
        hash.update(serde_json::to_vec(&self.ownership).expect("serializable ownership registry"));
        hash.update(serde_json::to_vec(&self.companies).expect("serializable company registry"));
        hash.update(serde_json::to_vec(&self.people).expect("serializable person registry"));
        hash.update((self.values.len() as u64).to_le_bytes());
        self.values
            .iter()
            .for_each(|value| hash.update(value.to_le_bytes()));
        if !self.ground.is_empty() {
            hash.update((self.ground.len() as u64).to_le_bytes());
            self.ground.iter().for_each(|place| {
                hash.update(place.cell.to_le_bytes());
                hash.update(place.rows.to_le_bytes());
            });
        }
        if !self.commercial_history.is_empty() {
            hash.update((self.commercial_history.len() as u64).to_le_bytes());
            self.commercial_history
                .iter()
                .for_each(|word| hash.update(word.to_le_bytes()));
        }
        match &self.research {
            None => hash.update([0]),
            Some(research) => {
                hash.update([1]);
                hash.update((research.profile.len() as u64).to_le_bytes());
                hash.update(research.profile.as_bytes());
                hash.update((research.table_hash.len() as u64).to_le_bytes());
                hash.update(research.table_hash.as_bytes());
                hash.update((research.configuration_hash.len() as u64).to_le_bytes());
                hash.update(research.configuration_hash.as_bytes());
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
