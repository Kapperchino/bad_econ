use super::Markets;
use super::Provisioning;
use super::joint::{self, Party};
use crate::{
    configuration::Configuration,
    market::{assignment::Buyers, exchange, feedback},
    phases::collect_household_rent,
    routing::{cartage, railway},
};
use anyhow::Result;
use bad_econ_compute::gpu::ledger::Scope;
use bad_econ_domain::{Good, Market, PhaseEvidence, StoreNetwork};
use bad_econ_world::crowds::{self, Gathering};

pub(crate) fn provision(markets: &mut Markets<'_>, evidence: &mut PhaseEvidence) -> Result<()> {
    exchange::open_desks(markets.world);
    railway::refresh_quotes(markets.world);
    markets.runtime.network_activity = railway::open_trade(markets.world)?;
    let result = shop(markets);
    railway::close_trade(markets.world);
    result?;
    feedback::apply(markets.world);
    cartage::haul(markets.world)?;
    markets.market_result(evidence)
}

fn shop(markets: &mut Markets<'_>) -> Result<()> {
    let fairs = fairs(
        markets.world.config(),
        &markets.world.scenario.goods_markets(),
    );
    let meter = markets.world.device.meter.clone();
    meter.within(
        Scope::Market,
        || "grain collection".to_string(),
        || joint::collect_grain(markets),
    )?;
    let crowds = meter.within(
        Scope::Market,
        || "gather the shoppers".to_string(),
        || crowds::gather(markets.world, Gathering::ByWealth),
    );
    fairs
        .iter()
        .try_for_each(|parties| Party::clear_all(parties, &crowds, markets))?;
    if markets.world.scenario.config().rent.is_some() {
        markets.world.play().run(collect_household_rent);
    }
    Ok(())
}

fn fairs(config: &Configuration, markets: &[Market]) -> Vec<Vec<Party>> {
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
    beside(necessities, Party::building(markets))
        .into_iter()
        .chain(comforts)
        .collect()
}

pub struct ProvisionMarket {
    pub market: Market,
    pub provisioning: Provisioning,
}

impl ProvisionMarket {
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
            Party::clear_all(
                &[party],
                &crowds::gather(markets.world, Gathering::ByWealth),
                markets,
            )
        })
    }
}
