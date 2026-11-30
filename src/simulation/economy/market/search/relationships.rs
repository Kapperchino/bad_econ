use super::*;
use crate::domain::{CommercialAccount, RetailAccount, enterprise::CommercialNetworks};

#[cube]
pub(in crate::simulation::economy) fn field(
    config: &EconomyConfig,
    #[comptime] account: CommercialAccount,
) -> u32 {
    config.fields - comptime!((RetailAccount::FIELDS + CommercialAccount::FIELDS) as u32)
        + comptime!(account as u32)
}

#[derive(CubeType)]
pub(super) struct Relationship {
    pub(super) supplier: u32,
    pub(super) volume: Ticks,
}

#[cube]
impl Relationship {
    pub(super) fn load(ledger: &Ledger<'_>, buyer: u32, good: u32, day: u32) -> Self {
        let config = ledger.config;
        let key = ledger.value_at(
            field(config, comptime!(CommercialAccount::Supplier)) + good - 1,
            buyer,
        );
        let id = key.extract(LOW_WORD);
        let last_trade = key.extract(HIGH_WORD);
        let active = id < config.actors
            && id != buyer
            && day >= last_trade
            && day - last_trade <= comptime!(CommercialNetworks::RELATIONSHIP_DAYS);
        let volume = ledger.value_at(
            field(config, comptime!(CommercialAccount::Volume)) + good - 1,
            buyer,
        );
        Relationship {
            supplier: select(active && !equal(volume, zero()), id, NO_ACTOR),
            volume: select(active, volume, zero()),
        }
    }

    pub(super) fn record(
        ledger: &mut Ledger<'_>,
        buyer: u32,
        seller: u32,
        good: u32,
        day: u32,
        quantity: Ticks,
    ) {
        let config = ledger.config;
        let prior = Self::load(&*ledger, buyer, good, day);
        let volume = plus(
            select(prior.supplier == seller, prior.volume, zero()),
            quantity,
        );
        ledger.set_at(
            field(config, comptime!(CommercialAccount::Supplier)) + good - 1,
            buyer,
            ticks(seller, day),
        );
        ledger.set_at(
            field(config, comptime!(CommercialAccount::Volume)) + good - 1,
            buyer,
            select(
                volume.faults.is_empty(),
                volume.value,
                ticks(u32::MAX, u32::MAX),
            ),
        );
    }
}
