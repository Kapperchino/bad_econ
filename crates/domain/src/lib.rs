#[macro_export]
macro_rules! enumerated {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident $(= $value:expr)?),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis enum $name {
            $($(#[$variant_meta])* $variant $(= $value)?),+
        }

        impl $name {
            pub const ALL: [Self; [$($name::$variant),+].len()] = [$($name::$variant),+];
        }
    };
}

pub mod arithmetic;
pub mod ledger;

mod actors;
mod audit;
mod checkpoint;
pub mod codes;
mod goods;
mod inspection;
pub mod legislation;
mod observation;
mod phase;
mod policy;
mod scenario;
mod state;
mod values;

pub use actors::{
    Actor, ActorKind, ActorRows, AssignedRow, Establishments, Identity, Position, Row,
};
pub use audit::StateAudit;
pub use checkpoint::{Checkpoint, Restored};
pub use goods::{Good, GoodKind, HomeUse, PerGood};
pub use inspection::{Inspection, InspectionRequest};
pub use legislation::{Amendment, Chapter, Legislation, Statute};
pub use observation::{MarketObservation, ObservationSnapshot, QuoteDistribution};
pub use phase::{Market, Phase, PhaseEvidence};
pub use policy::PerMille;
pub use scenario::{
    DemographicRecords, Experiment, MillModel, SCENARIO_VERSION, Scenario, ScenarioConfig,
    ScenarioFeature, ScenarioVersion, StoreNetwork, UnitSizing,
};
pub use state::{
    BASE_FIELDS, CONSUMPTION_FIELDS, ColumnIndex, CommercialAccount, Field, GoodAccount,
    GroundSurvey, LayoutColumn, NextIdentity, OccupiedGround, PRODUCTION_FIELDS, RetailAccount,
    RetailHistory, STATE_HASH_VERSION, State, StateColumn, StateLayout, TRANSIT_FIELDS,
    USED_FIELDS,
};

pub mod bargaining;
pub mod calendar;
mod cohorts;
pub mod company;
mod compression;
pub use compression::Compressed;
pub mod demography;
pub mod diagnostics;
mod employment;
mod firms;
mod savings;
pub use employment::HiringTerm;
mod clusters;
pub mod commerce;
mod crews;
pub mod enterprise;
pub mod finance;
pub mod food;
mod groups;
pub mod handicrafts;
pub use groups::{
    AVERAGED_FIELDS, BAND_WORDS, CASH_WORDS, COMMON_FIELDS, CREW_DUTIES, CREW_SEATS, CREW_WORDS,
    Detail, GroupTarget, HOME_SEATS, HOME_WORDS, HOUSEHOLD_BANDS, Home, Kinship, MILL_SEATS,
    MILL_WORDS, PURSE_WORDS, Parting, SEAT_WORDS, SHARED_FIELDS, TRIAL_WORDS, TRIALS,
};
mod households;
pub mod industry;
pub mod inputs;
pub use inputs::InputTicks;
pub mod labor;
pub mod landlords;
pub mod measures;
mod mergers;
pub use crews::{Cell as LinkCell, Link as FirmLink};
pub use measures::{Bulk, Vehicle};
pub use mergers::{FirmLinks, Mergers, Review};
pub mod network;
pub mod occupations;
mod payroll;
pub mod position;
mod prices;
pub mod property;
mod rent;
pub use rent::{FIRM_RENT_GRACE_DAYS, HousingState, RentPolicy};
pub use values::StateValues;
pub mod railway;
pub mod recipes;
pub mod research;
pub mod service;
pub mod shifts;
pub mod storage;
pub use households::{HouseholdLiquidity, HouseholdPolicy, MOVING_FARE};
pub use industry::{Economy, ProductionMethod, Technology};
mod population;
mod resources;
mod supply;
pub use payroll::{MAX_TAX_BRACKETS, PAYROLL_SCALE, PayrollPolicy, TaxBracket};
pub use population::{
    BehaviorPolicy, FirmSeed, HouseholdSeed, InitialTotals, Population, ShopDiscovery, Technique,
};
pub use resources::{ProductionSite, ResourceMap, ResourceRegion, SiteArea};
