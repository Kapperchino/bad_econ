use super::Good;

pub const GRAMS_PER_KILOGRAM: u32 = 1_000;
const MILLILITRES_PER_CUBIC_METRE: u64 = 1_000_000;
const GOODS_TRAIN_WAGON_TENTHS: u32 = 217;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bulk {
    pub grams: u32,
    pub millilitres: u32,
}

impl Bulk {
    const SERVICE: Self = Self {
        grams: 0,
        millilitres: 0,
    };

    pub const fn of(good: Good) -> Self {
        match good {
            Good::Grain => Self::packed(1_000, 875),
            Good::Flour => Self::packed(1_000, 845),
            Good::Bread => Self::packed(500, 250),
            Good::Iron => Self::packed(59_000, 2_000),
            Good::Coal => Self::packed(16_000, 755),
            Good::Steel => Self::packed(380_000, 2_000),
            Good::Flax => Self::packed(14, 410),
            Good::Linen => Self::packed(560, 400),
            Good::Cloth => Self::packed(2_500, 400),
            Good::Clothes => Self::packed(5_000, 350),
            Good::Wood => Self::packed(240, 520),
            Good::Tools => Self::packed(5_000, 1_200),
            Good::Furniture => Self::packed(5_500, 100),
            Good::Cotton => Self::packed(10, 230),
            Good::Dye => Self::packed(9, 500),
            Good::Glass => Self::packed(1_000, 190),
            Good::Locomotives => Self::packed(1_780_000, 400),
            Good::LuxuryClothes => Self::packed(2_200, 200),
            Good::LuxuryFurniture => Self::packed(1_700, 80),
            Good::Fodder => Self::packed(1_000, 500),
            Good::Construction | Good::Housing | Good::Railway => Self::SERVICE,
        }
    }

    const fn packed(grams: u32, kilograms_per_cubic_metre: u32) -> Self {
        Self {
            grams,
            millilitres: (grams as u64 * MILLILITRES_PER_CUBIC_METRE)
                .div_ceil(kilograms_per_cubic_metre as u64 * GRAMS_PER_KILOGRAM as u64)
                as u32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vehicle {
    Cart,
    Wagon,
}

impl Vehicle {
    pub const fn payload_kilograms(self) -> u32 {
        match self {
            Self::Cart => 1_016,
            Self::Wagon => 4_572,
        }
    }

    pub const fn body_litres(self) -> u32 {
        match self {
            Self::Cart => 1_133,
            Self::Wagon => 7_686,
        }
    }

    pub const fn goods_train_kilograms() -> u32 {
        Self::Wagon.payload_kilograms() * GOODS_TRAIN_WAGON_TENTHS / 10
    }

    pub fn freight_grams(self, good: Good) -> u32 {
        let bulk = Bulk::of(good);
        let stowed = (u64::from(bulk.millilitres) * u64::from(self.payload_kilograms()))
            .div_ceil(u64::from(self.body_litres()));
        stowed.max(u64::from(bulk.grams)).max(1) as u32
    }

    pub fn load(self, good: Good) -> u64 {
        u64::from(self.payload_kilograms()) * u64::from(GRAMS_PER_KILOGRAM)
            / u64::from(self.freight_grams(good))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cart_fills_by_weight_or_by_space() {
        let kilograms = |vehicle: Vehicle, good: Good| {
            vehicle.load(good) * u64::from(Bulk::of(good).grams) / u64::from(GRAMS_PER_KILOGRAM)
        };
        assert_eq!(kilograms(Vehicle::Cart, Good::Grain), 991);
        assert_eq!(kilograms(Vehicle::Cart, Good::Coal), 848);
        assert_eq!(kilograms(Vehicle::Cart, Good::Cotton), 254);
        assert_eq!(kilograms(Vehicle::Cart, Good::Furniture), 110);
        assert_eq!(kilograms(Vehicle::Wagon, Good::Coal), 4_560);
        assert_eq!(kilograms(Vehicle::Wagon, Good::Cotton), 1_693);
        assert_eq!(Vehicle::goods_train_kilograms(), 99_212);
    }

    #[test]
    fn services_weigh_nothing_but_still_count_a_gram() {
        assert_eq!(Vehicle::Cart.freight_grams(Good::Construction), 1);
        assert_eq!(Vehicle::Wagon.freight_grams(Good::Housing), 1);
    }
}
