use super::*;
use crate::simulation::gpu::random::mix;

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct ShopKnowledge {
    regular: u32,
    salt: u32,
    discovery: u32,
}

#[cube]
impl ShopKnowledge {
    pub(in crate::simulation::economy) fn new(
        config: &EconomyConfig,
        parameters: &EconomyParameters,
        regular: u32,
        buyer: u32,
    ) -> Self {
        ShopKnowledge {
            regular,
            salt: mix(buyer ^ mix(config.checkout_seed ^ mix(parameters.day))),
            discovery: config.shop_discovery,
        }
    }

    pub(in crate::simulation::economy) fn in_market(
        ledger: &Ledger<'_>,
        parameters: &EconomyParameters,
        buyer: u32,
    ) -> Self {
        let mut regular = 0u32;
        if comptime!(parameters.market == MarketFlag::Household) {
            regular = ledger.number(Field::BreadShop, buyer);
        }
        ShopKnowledge::new(ledger.config, parameters, regular, buyer)
    }

    pub(in crate::simulation::economy) fn knows(&self, seller: u32) -> bool {
        let draw = (u64::cast_from(mix(seller ^ self.salt)) * 1000u64) >> 32u64;
        seller + 1 == self.regular || draw < u64::cast_from(self.discovery)
    }
}
