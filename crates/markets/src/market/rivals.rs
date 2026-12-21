use crate::*;
use bad_econ_core::{system::Group, table::Ref};
use bad_econ_domain::enterprise::{CommercialNetworks, EnterpriseState};
use bad_econ_world::tables::{Broker, Brokers};

#[derive(CubeType)]
pub struct Rivals {
    pub count: u32,
    pub delivered: u32,
}

#[cube]
impl Rivals {
    pub fn around(
        economy: &EconomyView<'_>,
        brokers: &Brokers,
        site: u32,
        good: u32,
        group: &Group,
    ) -> Rivals {
        let config = economy.ledger.config;
        let mut rivals = Rivals {
            count: 0u32,
            delivered: u32::MAX,
        };
        match comptime!(config.commercial_networks) {
            CommercialNetworks::Enabled => {
                let mut slot = group.lane();
                while slot < brokers.count() {
                    let firm = brokers.at(Ref::<Broker>::new(slot)).firm().row();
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
        }
    }

    fn consider(&mut self, economy: &EconomyView<'_>, site: u32, firm: u32, good: u32) {
        let ledger = &economy.ledger;
        if economy.profiles.at(Ref::new(firm)).kind().bits() == good
            && firm != site
            && pricing::distributor(ledger, firm)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
        {
            let ask = pricing::posted_price(economy, firm, good);
            let site_at = economy.profiles.at(Ref::new(site)).location();
            let distance = site_at.distance(&economy.profiles.at(Ref::new(firm)).location());
            let stocked = !equal(
                ledger.good_value(GoodAccount::Inventory, good, firm),
                zero(),
            );
            if ask > 0 && stocked && distance <= ledger.config.search_radius {
                let landed = ask + cartage::trip_rate(ledger.config, good, distance);
                self.delivered = min(landed, self.delivered);
                self.count += 1;
            }
        }
    }
}
