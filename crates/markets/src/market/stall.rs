use super::{
    assignment::{Buyers, Homes},
    handling::Start,
    purses::{Fund, Lent, PurseRule},
};
use crate::{configuration::Configuration, *};
use bad_econ_compute::Device;
use bad_econ_core::world::World as CoreWorld;
use bad_econ_core::{parameters, play::Play, table::TableName, world::TableStore};
use bad_econ_domain::codes::WordCode;
use bad_econ_world::{crowds::Standing, world::World};

pub struct Seller;

impl TableName for Seller {
    const NAME: &'static str = "Seller";
}

impl Seller {
    pub fn rows(device: &Device, config: &Configuration, first: u32) -> TableStore {
        TableStore::numbered::<Self>(device, (config.actors - first) as usize)
            .from_row(first as usize)
    }
}

#[parameters]
pub struct Stall {
    #[cube(comptime)]
    side: Buyers,
    #[cube(comptime)]
    purse: PurseRule,
    errand: u32,
    tier: u32,
    urgent: u32,
    goods: u32,
    first_buyer: u32,
    first_seller: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Delivery {
    Individual,
    Savings,
    Restock(u32),
    Income,
}

impl Delivery {
    pub(super) fn of(terms: &EconomyParameters) -> Self {
        let staples = [Good::Bread.word(), Good::Coal.word(), Good::Wood.word()];
        match Fund::of(terms.market) {
            Fund::Savings => Self::Savings,
            Fund::Income if staples.contains(&terms.good) => Self::Restock(terms.good),
            Fund::Income => Self::Income,
        }
    }
}

#[parameters]
pub struct Payment {
    #[cube(comptime)]
    delivery: Delivery,
}

#[parameters]
pub struct Pitch {
    #[cube(comptime)]
    homes: Homes,
    #[cube(comptime)]
    start: Start,
}

#[cube]
pub(super) fn whole(amount: Ticks) -> u32 {
    select(
        amount.extract(HIGH_WORD) > 0,
        u32::MAX,
        amount.extract(LOW_WORD),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Company {
    Alone,
    Crowds,
}

pub struct Booth<'a> {
    pub world: &'a World,
    stage: CoreWorld,
    pub stall: Stall,
    pub parameters: EconomyParameters,
}

impl<'a> Booth<'a> {
    pub fn open(
        world: &'a World,
        purses: &impl Lent,
        stall: Stall,
        parameters: EconomyParameters,
    ) -> Self {
        let sellers = Seller::rows(&world.device, world.config(), stall.first_seller);
        Self {
            world,
            stage: world.beside(purses.tables().into_iter().chain([sellers])),
            stall,
            parameters,
        }
    }

    pub fn company(&self) -> Company {
        match self.stage.tables.get(Standing::NAME) {
            Some(_) => Company::Crowds,
            None => Company::Alone,
        }
    }

    pub fn pitch(&self) -> Pitch {
        Pitch {
            homes: Homes::of(self.world.config(), self.parameters.market),
            start: Start::of(self.stall.tier),
        }
    }

    pub fn beside(&self, tables: impl IntoIterator<Item = TableStore>) -> CoreWorld {
        self.stage.beside(tables)
    }

    pub fn day(&self) -> Play<'_> {
        let Self {
            stage,
            stall,
            parameters,
            ..
        } = self;
        stage
            .play()
            .tune(*parameters)
            .tune(*stall)
            .tune(Payment {
                delivery: Delivery::of(parameters),
            })
            .tune(self.pitch())
    }
}
