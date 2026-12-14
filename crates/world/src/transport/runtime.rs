use super::RouteAvailability;
use crate::configuration::Configuration;
use crate::parameters::EconomyParameters;
use crate::subsystem::Trace;
use crate::world::World;
use anyhow::Result;
use bad_econ_core::{Ticks, record, stream::StreamStore};
use bad_econ_domain::Scenario;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransportStage {
    Quotes,
    Operations,
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkActivity {
    Active,
    Dormant,
}

impl NetworkActivity {
    pub fn either(self, other: Self) -> Self {
        match (self, other) {
            (Self::Dormant, Self::Dormant) => Self::Dormant,
            _ => Self::Active,
        }
    }

    pub fn availability(self) -> RouteAvailability {
        match self {
            Self::Active => RouteAvailability::Available,
            Self::Dormant => RouteAvailability::Dormant,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookingExecution {
    Synchronous,
    Buffered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookingPlan {
    Booked,
    Skipped,
}

impl BookingPlan {
    pub fn either(self, other: Self) -> Self {
        match (self, other) {
            (Self::Skipped, Self::Skipped) => Self::Skipped,
            _ => Self::Booked,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BookingStorage {
    Allocated,
    Unallocated,
}

impl BookingStorage {
    pub fn either(self, other: Self) -> Self {
        match (self, other) {
            (Self::Allocated, Self::Allocated) => Self::Allocated,
            _ => Self::Unallocated,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TradeSession {
    pub execution: BookingExecution,
    pub trace: Trace,
}

#[derive(Clone, Copy)]
pub struct TradeBooking<'a> {
    pub proposals: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
    pub parameters: EconomyParameters,
    pub session: TradeSession,
    pub consignments: Option<&'a StreamStore>,
}

#[record]
pub struct Consignment {
    pub buyer: u32,
    pub seller: u32,
    pub good: u32,
    pub bought: u32,
    pub amount: Ticks,
}

pub trait TransportRuntime {
    fn run(_world: &World, _stage: TransportStage) -> Result<()> {
        Ok(())
    }

    fn open_trade(_world: &mut World, _session: TradeSession) -> Result<NetworkActivity> {
        Ok(NetworkActivity::Dormant)
    }

    fn close_trade(_world: &mut World, _session: TradeSession) -> Result<()> {
        Ok(())
    }

    fn haul(_world: &World) -> Result<()> {
        Ok(())
    }

    fn booking(_scenario: &Scenario) -> BookingPlan {
        BookingPlan::Skipped
    }

    fn plan(_world: &World, _trade: &TradeBooking<'_>) -> BookingPlan {
        BookingPlan::Skipped
    }

    fn snapshot(_world: &World, _trade: &TradeBooking<'_>) -> Result<()> {
        Ok(())
    }

    fn book(_world: &mut World, _trade: &TradeBooking<'_>) -> Result<()> {
        Ok(())
    }

    fn finish(_world: &mut World, _trade: &TradeBooking<'_>) -> Result<()> {
        Ok(())
    }

    fn consign(_world: &mut World, _trade: &TradeBooking<'_>) -> Result<()> {
        Ok(())
    }

    fn storage(_config: &Configuration) -> BookingStorage {
        BookingStorage::Allocated
    }

    fn reserve(_world: &mut World, _bookings: u64) -> Result<()> {
        Ok(())
    }

    fn memory_words(_scenario: &Scenario, _actors: u64) -> u64 {
        0
    }
}
