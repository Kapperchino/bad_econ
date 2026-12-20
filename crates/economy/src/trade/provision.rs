use super::Markets;
use super::Provisioning;
use super::joint::{self, Party};
use crate::{
    configuration::Configuration,
    market::{assignment::Buyers, exchange, feedback},
    routing::Modes,
    transport::{TransportRuntime, TransportStage},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{CONTROL_WORDS, FAULT_KINDS, FAULT_WORD, FaultFlags},
};
use bad_econ_domain::{Good, Market, PhaseEvidence, StoreNetwork};

pub struct ProvisionMarket {
    pub market: Market,
    pub provisioning: Provisioning,
}

enum Course {
    GrainCollection,
    Fair(Vec<Party>),
    Rent,
}

impl Course {
    fn clear(self, markets: &mut Markets<'_>) -> Result<()> {
        match self {
            Self::GrainCollection => joint::collect_grain(markets),
            Self::Fair(parties) => Party::clear_all(&parties, markets),
            Self::Rent => {
                if markets.world.scenario.config().rent.is_some() {
                    markets
                        .world
                        .hosted()?
                        .run(crate::phases::actors::collect_household_rent);
                }
                Ok(())
            }
        }
    }
}

impl ProvisionMarket {
    pub(crate) fn provision(markets: &mut Markets<'_>, evidence: &mut PhaseEvidence) -> Result<()> {
        exchange::open_desks(markets.world.hosted()?);
        Modes::run(markets.world, TransportStage::Quotes)?;
        markets.runtime.network_activity = Modes::open_trade(markets.world)?;
        let result = Self::sequence(
            &markets.world.economy.config,
            &markets.world.scenario.goods_markets(),
        )
        .into_iter()
        .try_for_each(|course| course.clear(markets));
        let closed = Modes::close_trade(markets.world);
        result.and(closed)?;
        feedback::apply(&markets.world.hosted()?, &markets.runtime.feedback);
        Modes::haul(markets.world)?;
        let [feedback, hauled] = markets.world.device.read_ranges([
            bad_econ_compute::gpu::device::WordRange::prefix(
                &markets.runtime.feedback,
                FAULT_WORD + FAULT_KINDS,
            ),
            bad_econ_compute::gpu::device::WordRange::prefix(
                &markets.world.economy.control,
                CONTROL_WORDS,
            ),
        ])?;
        markets
            .clearing()
            .record_market_result(ControlWords::from(hauled).layout()?, evidence)?;
        FaultFlags::read(&feedback)?.into_result()?;
        Ok(())
    }

    fn sequence(config: &Configuration, markets: &[Market]) -> Vec<Course> {
        let heating = config.heating_per_person;
        let each = |party: Party| {
            party
                .by_homes(config)
                .into_iter()
                .map(|party| vec![party])
                .collect::<Vec<_>>()
        };
        let beside = |mut fairs: Vec<Vec<Party>>, party: Party| {
            let last = fairs.pop().into_iter().flatten().chain([party]).collect();
            fairs.push(last);
            fairs
        };
        let necessities = each(Party::necessities(markets, heating));
        let comforts = each(Party::comforts(markets, heating));
        let trade = Party::trade(markets);
        let comforts = match config.store_network {
            StoreNetwork::Separate => beside(comforts, trade),
            StoreNetwork::Combined => std::iter::once(vec![trade]).chain(comforts).collect(),
        };
        std::iter::once(Course::GrainCollection)
            .chain(
                beside(necessities, Party::building(markets))
                    .into_iter()
                    .chain(comforts)
                    .map(Course::Fair),
            )
            .chain([Course::Rent])
            .collect()
    }

    pub fn clear(self, markets: &mut Markets<'_>) -> Result<()> {
        if let Market::Input(Good::Grain) = self.market {
            joint::collect_grain(markets)?;
        }
        Buyers::of(self.market).iter().try_for_each(|&side| {
            let visit = match side {
                Buyers::Shoppers => self.provisioning,
                Buyers::Firms => Provisioning::Standard,
            };
            let party = Party::of(side, visit, &[self.market], |_| true);
            Party::clear_all(&[party], markets)
        })
    }
}
