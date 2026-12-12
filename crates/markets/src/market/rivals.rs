use crate::*;
use bad_econ_domain::enterprise::EnterpriseState;

#[derive(CubeType)]
pub struct Rivals {
    pub count: u32,
    pub delivered: u32,
    pub nearest: u32,
}

#[cube]
impl Rivals {
    pub fn around(economy: &EconomyView<'_>, site: u32, good: u32) -> Rivals {
        let config = economy.ledger.config;
        let mut rivals = Rivals {
            count: 0u32,
            delivered: u32::MAX,
            nearest: u32::MAX,
        };
        let mut firm = config.first_firm;
        while firm < config.actors {
            rivals.consider(economy, site, firm, good);
            firm += 1;
        }
        rivals
    }

    fn consider(&mut self, economy: &EconomyView<'_>, site: u32, firm: u32, good: u32) {
        let ledger = &economy.ledger;
        let ask = pricing::posted_price(economy, firm, good);
        let distance = economy.actors.distance(site, firm);
        let rival = firm != site
            && economy.actors.kind(firm).bits() == good
            && pricing::distributor(ledger, firm)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
            && ask > 0
            && distance <= ledger.config.search_radius;
        let landed = ask + cartage::trip_rate(ledger.config, distance);
        self.nearest = select(rival && distance < self.nearest, distance, self.nearest);
        self.delivered = select(rival && landed < self.delivered, landed, self.delivered);
        self.count += u32::cast_from(rival);
    }
}
