use crate::{ActorKind, Good, Technique, enterprise::EnterpriseModel};
use serde::{Deserialize, Serialize};

pub const DAY_MINUTES: u32 = 1440;
pub const MAXIMUM_WORKDAY: u32 = 840;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusinessDay {
    open: u64,
    limit: u64,
}

impl BusinessDay {
    pub fn new(open: u64, customary: u64, limit: u64) -> Self {
        Self {
            open: open.max(customary),
            limit,
        }
    }

    pub fn turns(self, shift: u64) -> u64 {
        ((2 * self.open + shift) / (2 * shift).max(1)).max(1)
    }

    pub fn shift(self, labor: u64) -> u64 {
        match labor > self.limit {
            true => self.limit.min(self.open / self.turns(self.limit)),
            false => labor,
        }
    }

    pub fn roster(self, positions: u64, labor: u64) -> u64 {
        positions * self.turns(self.shift(labor)) / self.turns(labor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handling {
    pub minutes: u64,
    pub units: u64,
}

impl Handling {
    pub fn within(self, shift: u64) -> Self {
        match self.minutes > shift {
            true => Self {
                minutes: shift,
                units: (self.units * shift / self.minutes).max(1),
            },
            false => self,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counter {
    pub batch: Handling,
    pub turns: u64,
    pub longest: u64,
    pub daily: u64,
}

impl Counter {
    pub fn new(customary: Handling, open: u64, workday: u64, limit: u64) -> Self {
        let batches = workday / customary.minutes.max(1);
        let full = (batches.max(1)) * customary.minutes;
        let day = BusinessDay::new(open, full, limit);
        let shift = day.shift(full);
        let batch = customary.within(shift);
        let turns = match shift < full {
            true => day.turns(shift),
            false => 1,
        };
        let longest = (shift / batch.minutes.max(1)).max(1);
        Self {
            batch,
            turns,
            longest,
            daily: (batches * customary.units).min(turns * longest * batch.units),
        }
    }

    pub fn roster(self, positions: u64, output: u64) -> u64 {
        match self.turns {
            1 => positions,
            _ => (positions * self.daily).div_ceil(output.max(1)),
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
        Practice,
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
            Self::Building
            | Self::Woodworking
            | Self::Engineering
            | Self::Glasshouse
            | Self::Practice => 600,
            Self::Colliery
            | Self::Ironworks
            | Self::FlourMill
            | Self::Warehouse
            | Self::Railway => 720,
            Self::Bakehouse | Self::Needlework | Self::Shop => 840,
        }
    }

    pub fn of(kind: ActorKind, model: EnterpriseModel) -> Option<Self> {
        match (kind, Self::trading(model)) {
            (ActorKind::Household, _) => None,
            (ActorKind::Firm(_), Some(trade)) => Some(trade),
            (ActorKind::Firm(Good::Railway), None) => Some(Self::Railway),
            (ActorKind::Firm(good), None) => Self::producing(good),
        }
    }

    pub const fn opening_minutes(self) -> u32 {
        match self {
            Self::Ironworks | Self::Glasshouse | Self::FlourMill | Self::Railway => DAY_MINUTES,
            Self::Bakehouse => 1080,
            Self::Needlework => 960,
            Self::Shop => 900,
            Self::Colliery | Self::Warehouse => 720,
            Self::Farm | Self::TextileMill | Self::Engineering => 630,
            Self::Building | Self::Woodworking | Self::Practice => 600,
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

    fn day(trade: Trade, limit: u64) -> (u64, u64) {
        let labor = u64::from(trade.minutes());
        let day = BusinessDay::new(trade.opening_minutes().into(), labor, limit);
        (day.shift(labor), day.roster(100, labor))
    }

    #[test]
    fn turns_fit_inside_the_hours_a_trade_keeps() {
        assert_eq!(day(Trade::Ironworks, 1440), (720, 100));
        assert_eq!(day(Trade::Ironworks, 480), (480, 150));
        assert_eq!(day(Trade::TextileMill, 480), (480, 100));
        assert_eq!(day(Trade::TextileMill, 360), (315, 200));
        assert_eq!(day(Trade::Colliery, 480), (360, 200));
        assert_eq!(day(Trade::Bakehouse, 480), (480, 200));
        assert_eq!(day(Trade::Building, 480), (480, 100));
        for trade in Trade::ALL {
            let labor = u64::from(trade.minutes());
            let open = u64::from(trade.opening_minutes());
            assert!(open >= labor, "{trade:?}");
            for limit in (360..=840).step_by(30) {
                let day = BusinessDay::new(open, labor, limit);
                let shift = day.shift(labor);
                assert!(
                    shift <= limit.min(labor) || limit >= labor,
                    "{trade:?} {limit}"
                );
                assert!(day.turns(shift) * shift <= open || shift == labor);
            }
        }
    }

    #[test]
    fn shops_share_their_opening_hours_between_turns() {
        let shop = Handling {
            minutes: 840,
            units: 4032,
        };
        let counter = |limit| Counter::new(shop, 900, 880, limit);
        assert_eq!(counter(1440).daily, 4032);
        assert_eq!(counter(1440).turns, 1);
        assert_eq!(counter(720).daily, 3456);
        assert_eq!((counter(480).turns, counter(480).batch.minutes), (2, 450));
        assert_eq!(counter(480).daily, 4032);
    }

    #[test]
    fn a_short_workday_handles_goods_in_proportion() {
        let shop = Handling {
            minutes: 840,
            units: 4032,
        };
        assert_eq!(shop.within(1440), shop);
        assert_eq!(
            shop.within(480),
            Handling {
                minutes: 480,
                units: 2304
            }
        );
    }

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
