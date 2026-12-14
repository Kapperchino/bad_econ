use super::MarketsRef;
use super::{MatchingRound, Provisioning};
use crate::{EconomyStage, buffers::EconomyBuffers, parameters::EconomyParameters};
use anyhow::Result;
use bad_econ_domain::{Market, Phase};

pub struct FeedbackStages<'a> {
    markets: MarketsRef<'a>,
}

impl<'a> FeedbackStages<'a> {
    pub(crate) fn new(markets: MarketsRef<'a>) -> Self {
        Self { markets }
    }

    pub(crate) fn retail_feedback(
        &self,
        market: Market,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<()> {
        let parameters = self.markets.context().parameters(
            Phase::ProvisionPurchase,
            market,
            self.markets.world.metadata.actors.len(),
            round,
            provisioning,
        )?;
        self.feedback_operation(
            EconomyStage::RetailOrders,
            self.markets.world.metadata.actors.len()
                - self.markets.world.economy.config.first_firm as usize,
            &parameters,
        );
        Ok(())
    }

    pub(crate) fn feedback_operation(
        &self,
        stage: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
    ) {
        EconomyBuffers {
            control: &self.markets.runtime.market.work.feedback,
            ..self.markets.context().market_buffers()
        }
        .run(stage, count, parameters)
    }
}
