use super::Markets;
use super::joint::{self, Party};
use super::{MarketReplay, Provisioning};
use crate::{
    EconomyStage,
    configuration::Configuration,
    market::{assignment::Buyers, exchange},
    routing::Modes,
    subsystem::Trace,
    transport::{TradeSession, TransportRuntime, TransportStage},
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::control::ControlWords,
    storage::flags::{CONTROL_WORDS, FAULT_KINDS, FAULT_WORD, FaultFlags},
};
use bad_econ_domain::{Good, Market, Phase, PhaseEvidence, StoreNetwork};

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
    fn clear(self, markets: &mut Markets<'_>, trace: Trace) -> Result<()> {
        match self {
            Self::GrainCollection => joint::collect_grain(markets.shared(), trace),
            Self::Fair(parties) => Party::clear_all(&parties, markets, trace),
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
    pub(crate) fn provision(
        markets: &mut Markets<'_>,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        exchange::open_desks(&markets.world.hosted()?);
        Modes::run(markets.world, TransportStage::Quotes)?;
        let session = TradeSession {
            execution: markets.runtime.modes.booking_execution,
            trace,
        };
        markets.runtime.modes.network_activity = Modes::open_trade(markets.world, session)?;
        let result = Self::sequence(
            &markets.world.economy.config,
            &markets.world.scenario.goods_markets(),
        )
        .into_iter()
        .try_for_each(|course| course.clear(markets, trace));
        let closed = Modes::close_trade(markets.world, session);
        result.and(closed)?;
        let parameters =
            markets
                .context()
                .phase_parameters(Phase::ProvisionPurchase, Market::Household, 0)?;
        markets.feedback().feedback_operation(
            EconomyStage::ApplyFeedback,
            markets.world.metadata.actors.len(),
            &parameters,
        );
        Modes::haul(markets.world)?;
        let [feedback, hauled] = markets.world.device.read_ranges([
            bad_econ_compute::gpu::device::WordRange::prefix(
                &markets.runtime.market.work.feedback,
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
        markets.runtime.modes.market_replay = MarketReplay::Reusable;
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

    pub fn clear(self, markets: &mut Markets<'_>, trace: Trace) -> Result<()> {
        if let Market::Input(Good::Grain) = self.market {
            joint::collect_grain(markets.shared(), trace)?;
        }
        Buyers::of(self.market).iter().try_for_each(|&side| {
            let visit = match side {
                Buyers::Shoppers => self.provisioning,
                Buyers::Firms => Provisioning::Standard,
            };
            let party = Party::of(side, visit, &[self.market], |_| true);
            Party::clear_all(&[party], markets, trace)
        })
    }
}
