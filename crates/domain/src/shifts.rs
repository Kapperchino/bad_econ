use crate::{Good, Technique, enterprise::EnterpriseModel};
use serde::{Deserialize, Serialize};

pub const MAXIMUM_SHIFT_UNITS: u32 = 10_000;
pub const MAXIMUM_BATCH_UNITS: u32 = 1_000_000;
pub const RAILWAY_PACKET_MINUTES: u32 = 60;

#[derive(Clone, Copy, Debug, Default, Hash, Serialize, Deserialize, PartialEq, Eq)]
pub enum ShiftLengths {
    #[default]
    Packets,
    Historical,
}

impl ShiftLengths {
    pub fn is_packets(&self) -> bool {
        *self == Self::Packets
    }

    pub fn producer(self, good: Good, technique: Technique) -> Technique {
        match (self, Trade::producing(good)) {
            (Self::Historical, Some(trade)) => trade.shift(technique),
            _ => technique,
        }
    }

    pub fn merchant(self, model: EnterpriseModel, technique: Technique) -> Technique {
        match (self, Trade::trading(model)) {
            (Self::Historical, Some(trade)) => trade.shift(technique),
            _ => technique,
        }
    }

    pub fn mill_minutes(self, packet: u32) -> u32 {
        match self {
            Self::Packets => packet,
            Self::Historical => Trade::FlourMill.minutes(),
        }
    }

    pub const fn railway_minutes(self) -> u32 {
        match self {
            Self::Packets => RAILWAY_PACKET_MINUTES,
            Self::Historical => Trade::Railway.minutes(),
        }
    }
}

enumerated! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Trade {
        Farm,
        FlourMill,
        Bakehouse,
        Colliery,
        Ironworks,
        TextileMill,
        Needlework,
        Woodworking,
        Engineering,
        Glasshouse,
        Building,
        Shop,
        Warehouse,
        Railway,
    }
}

impl Trade {
    pub fn producing(good: Good) -> Option<Self> {
        match good {
            Good::Grain | Good::Flax | Good::Cotton | Good::Dye => Some(Self::Farm),
            Good::Flour => Some(Self::FlourMill),
            Good::Bread => Some(Self::Bakehouse),
            Good::Coal => Some(Self::Colliery),
            Good::Iron | Good::Steel => Some(Self::Ironworks),
            Good::Linen | Good::Cloth => Some(Self::TextileMill),
            Good::Clothes | Good::LuxuryClothes => Some(Self::Needlework),
            Good::Wood | Good::Furniture | Good::LuxuryFurniture => Some(Self::Woodworking),
            Good::Tools | Good::Locomotives => Some(Self::Engineering),
            Good::Glass => Some(Self::Glasshouse),
            Good::Construction => Some(Self::Building),
            Good::Housing | Good::Railway | Good::Fodder => None,
        }
    }

    pub fn trading(model: EnterpriseModel) -> Option<Self> {
        match model {
            EnterpriseModel::Store => Some(Self::Shop),
            EnterpriseModel::Distributor => Some(Self::Warehouse),
            EnterpriseModel::Producer => None,
        }
    }

    pub const fn minutes(self) -> u32 {
        match self {
            Self::Farm | Self::TextileMill => 630,
            Self::Building | Self::Woodworking | Self::Engineering | Self::Glasshouse => 600,
            Self::Colliery
            | Self::Ironworks
            | Self::FlourMill
            | Self::Warehouse
            | Self::Railway => 720,
            Self::Bakehouse | Self::Needlework | Self::Shop => 840,
        }
    }

    pub fn longest() -> u32 {
        Self::ALL.into_iter().map(Self::minutes).max().unwrap_or(0)
    }

    pub fn shift(self, packet: Technique) -> Technique {
        let minutes = u64::from(self.minutes());
        let labor = u64::from(packet.labor_minutes.max(1));
        let limit = u64::from(MAXIMUM_SHIFT_UNITS);
        Technique {
            labor_minutes: self.minutes(),
            input_ticks: packet
                .input_ticks
                .map(|ticks| (u64::from(ticks) * minutes).div_ceil(labor).min(limit) as u32),
            output_ticks: (u64::from(packet.output_ticks) * minutes / labor).clamp(1, limit) as u32,
            crew: packet.crew,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inputs::InputTicks;

    #[test]
    fn historical_shifts_keep_output_per_minute() {
        let packet = Technique {
            labor_minutes: 20,
            input_ticks: InputTicks::each(25),
            output_ticks: 64,
            crew: Technique::SINGLE,
        };
        let bakehouse = ShiftLengths::Historical.producer(Good::Bread, packet);
        assert_eq!(bakehouse.labor_minutes, 840);
        assert_eq!(bakehouse.output_ticks, 64 * 42);
        assert_eq!(bakehouse.input_ticks, InputTicks::each(25 * 42));
        assert_eq!(ShiftLengths::Packets.producer(Good::Bread, packet), packet);
        assert_eq!(
            ShiftLengths::Historical.producer(Good::Railway, packet),
            packet
        );
        let shop = ShiftLengths::Historical.merchant(
            EnterpriseModel::Store,
            Technique {
                labor_minutes: 5,
                input_ticks: InputTicks::NONE,
                output_ticks: 24,
                crew: Technique::SINGLE,
            },
        );
        assert_eq!(
            (shop.labor_minutes, shop.input_ticks, shop.output_ticks),
            (840, InputTicks::NONE, 4032)
        );
        assert_eq!(Trade::longest(), 840);
    }
}
