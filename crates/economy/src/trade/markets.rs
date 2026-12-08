use super::{FeedbackJournal, FeedbackStages, MarketClearing, MarketContext};
use crate::runtime::EconomyRuntime;
use crate::world::World;

pub struct Markets<'a> {
    pub world: &'a mut World,
    pub runtime: &'a mut EconomyRuntime,
}

impl<'a> Markets<'a> {
    pub fn new(world: &'a mut World, runtime: &'a mut EconomyRuntime) -> Self {
        Self { world, runtime }
    }

    pub fn reborrow(&mut self) -> Markets<'_> {
        Markets {
            world: self.world,
            runtime: self.runtime,
        }
    }

    pub fn shared(&self) -> MarketsRef<'_> {
        MarketsRef {
            world: self.world,
            runtime: self.runtime,
        }
    }

    pub fn context(&self) -> MarketContext<'_> {
        self.shared().context()
    }

    pub fn feedback(&self) -> FeedbackStages<'_> {
        self.shared().feedback()
    }

    pub fn clearing(&mut self) -> MarketClearing<'_> {
        MarketClearing::new(self.reborrow())
    }

    pub fn journal(&mut self) -> FeedbackJournal<'_> {
        FeedbackJournal::new(self.reborrow())
    }
}

#[derive(Clone, Copy)]
pub struct MarketsRef<'a> {
    pub world: &'a World,
    pub runtime: &'a EconomyRuntime,
}

impl<'a> MarketsRef<'a> {
    pub fn new(world: &'a World, runtime: &'a EconomyRuntime) -> Self {
        Self { world, runtime }
    }

    pub fn context(self) -> MarketContext<'a> {
        MarketContext::new(self)
    }

    pub fn feedback(self) -> FeedbackStages<'a> {
        FeedbackStages::new(self)
    }
}
