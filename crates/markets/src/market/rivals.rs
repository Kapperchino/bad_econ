use crate::*;
use bad_econ_core::system::Group;
use bad_econ_domain::enterprise::{CommercialNetworks, EnterpriseState};

#[derive(CubeType)]
pub struct Rivals {
    pub count: u32,
    pub delivered: u32,
    pub nearest: u32,
}

#[cube]
impl Rivals {
    pub fn around(
        economy: &EconomyView<'_>,
        tables: &MarketTables,
        site: u32,
        good: u32,
        group: &Group,
    ) -> Rivals {
        let config = economy.ledger.config;
        let mut rivals = Rivals {
            count: 0u32,
            delivered: u32::MAX,
            nearest: u32::MAX,
        };
        match comptime!(config.commercial_networks) {
            CommercialNetworks::Enabled => {
                let mut slot = group.lane();
                while slot < config.brokers {
                    let firm = bad_econ_world::commerce::broker_actor(tables, slot);
                    rivals.consider(economy, site, firm, good);
                    slot += group.width();
                }
            }
            _ => {
                let mut firm = config.first_firm + group.lane();
                while firm < config.actors {
                    rivals.consider(economy, site, firm, good);
                    firm += group.width();
                }
            }
        }
        Rivals {
            count: group.sum(rivals.count),
            delivered: group.minimum(rivals.delivered),
            nearest: group.minimum(rivals.nearest),
        }
    }

    fn consider(&mut self, economy: &EconomyView<'_>, site: u32, firm: u32, good: u32) {
        let ledger = &economy.ledger;
        if economy.actors.kind(firm).bits() == good
            && firm != site
            && pricing::distributor(ledger, firm)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
        {
            let ask = pricing::posted_price(economy, firm, good);
            let distance = economy.actors.distance(site, firm);
            if ask > 0 && distance <= ledger.config.search_radius {
                let landed = ask + cartage::trip_rate(ledger.config, distance);
                self.nearest = min(distance, self.nearest);
                self.delivered = min(landed, self.delivered);
                self.count += 1;
            }
        }
    }
}
