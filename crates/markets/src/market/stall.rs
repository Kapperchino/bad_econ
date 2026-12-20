use super::{
    assignment::{Buyers, Homes},
    exchange::desks::Broker,
    feedback::{Feedback, FeedbackLaunch},
    handling::Start,
    purses::{PurseRule, Purses},
    search::quotes::{ShopIndex, ShopIndexLaunch},
};
use crate::{configuration::Configuration, *};
use bad_econ_compute::Device;
use bad_econ_core::{parameters, play::Play, table::TableName, world::TableStore};
use bad_econ_world::host::EconomyHost;
use burn_wgpu::CubeTensor;

pub struct Seller;

impl TableName for Seller {
    const NAME: &'static str = "Seller";
}

impl Seller {
    pub fn rows(device: &Device, config: &Configuration, first: u32) -> TableStore {
        TableStore::numbered::<Self>(device, (config.actors - first) as usize)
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
    goods: u32,
    first_buyer: u32,
    first_seller: u32,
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

#[derive(Clone, Copy)]
pub struct Ground<'a> {
    pub spatial: &'a CubeTensor,
    pub feedback: &'a CubeTensor,
}

pub struct Booth<'a> {
    pub host: EconomyHost<'a>,
    pub ground: Ground<'a>,
    pub stall: Stall,
    pub parameters: EconomyParameters,
}

impl<'a> Booth<'a> {
    pub fn open(
        host: &EconomyHost<'a>,
        ground: Ground<'a>,
        purses: &Purses,
        stall: Stall,
        parameters: EconomyParameters,
    ) -> Self {
        let rows = [
            Seller::rows(host.device(), host.config(), stall.first_seller),
            Broker::rows(host.device(), host.config()),
        ];
        Self {
            host: host.beside(purses.tables().into_iter().chain(rows)),
            ground,
            stall,
            parameters,
        }
    }

    pub fn pitch(&self) -> Pitch {
        Pitch {
            homes: Homes::of(self.host.config(), self.parameters.market),
            start: Start::of(self.stall.tier),
        }
    }

    pub fn reporting<'h>(&'h self, host: &'h EconomyHost<'a>) -> Play<'h, EconomyHost<'a>> {
        host.play().supply::<Feedback>(|| FeedbackLaunch {
            words: self.ground.feedback.buffer_arg(),
        })
    }

    pub fn day(&self) -> Play<'_, EconomyHost<'a>> {
        let Self {
            host,
            ground,
            stall,
            parameters,
            ..
        } = self;
        host.play()
            .supply::<MarketTables>(|| host.config().commercial_tables())
            .supply::<EconomyParameters>(|| parameters.launch())
            .supply::<ShopIndex>(|| ShopIndexLaunch {
                words: ground.spatial.buffer_arg(),
            })
            .supply::<Feedback>(|| FeedbackLaunch {
                words: ground.feedback.buffer_arg(),
            })
            .tune(*stall)
            .tune(self.pitch())
    }
}
