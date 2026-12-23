use crate::market::eligibility::Trader;
use crate::*;
use bad_econ_core::{
    system,
    system::{Clock, Group},
    table::{At, Reading, Ref},
};
use bad_econ_domain::enterprise::{CommercialNetworks, MerchantSite};
use bad_econ_world::{
    business::{distributor, merchant},
    stock::each_good,
    tables::{ActorRow, ActorView, Actors, Broker, Brokers, EachGood, Firm, FirmRow, Firms},
};

#[derive(CubeType)]
struct Contest<'a> {
    config: &'a EconomyConfig,
    profiles: &'a Profiles<Reading>,
    actors: &'a Actors,
    firms: &'a Firms,
    brokers: &'a Brokers,
}

#[cube]
impl<'a> Contest<'a> {
    fn new(
        config: &'a EconomyConfig,
        profiles: &'a Profiles<Reading>,
        actors: &'a Actors,
        firms: &'a Firms,
        brokers: &'a Brokers,
    ) -> Self {
        Contest::<'a> {
            config,
            profiles,
            actors,
            firms,
            brokers,
        }
    }
}

#[system(over = Firm, per = EachGood, lanes = Plane)]
pub fn survey_rivals(
    row: ActorRow,
    mut retail: FirmRow,
    good: At<EachGood>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    brokers: Brokers,
    clock: Clock,
    group: Group,
) {
    let site = row.view();
    let turn = clock.day() + site.id().row();
    if !profiles.at(Ref::beside(site.id())).kind().is_household()
        && merchant(&site)
        && turn.is_multiple_of(comptime!(MerchantSite::MARGIN_REVIEW_DAYS))
    {
        let contest = Contest::new(&config, &profiles, &actors, &firms, &brokers);
        let good = good.index() + 1;
        let rivals = Rivals::around(&contest, &site, good, &group);
        if group.leader() {
            let contested = rivals.count > 0 && rivals.delivered < u32::MAX;
            retail.set_retail_rival(
                each_good(good),
                ticks(select(contested, rivals.delivered, 0u32), 0),
            );
        }
    }
}

#[derive(CubeType)]
struct Rivals {
    count: u32,
    delivered: u32,
}

#[cube]
impl Rivals {
    fn around(contest: &Contest<'_>, site: &ActorView, good: u32, group: &Group) -> Rivals {
        let config = contest.config;
        let brokers = contest.brokers;
        let mut rivals = Rivals {
            count: 0u32,
            delivered: u32::MAX,
        };
        match comptime!(config.commercial_networks) {
            CommercialNetworks::Enabled => {
                let mut slot = group.lane();
                while slot < brokers.count() {
                    let firm = brokers.at(Ref::<Broker>::new(slot)).firm().row();
                    rivals.consider(contest, site, firm, good);
                    slot += group.width();
                }
            }
            _ => {
                let mut firm = config.first_firm + group.lane();
                while firm < config.actors {
                    rivals.consider(contest, site, firm, good);
                    firm += group.width();
                }
            }
        }
        Rivals {
            count: group.sum(rivals.count),
            delivered: group.minimum(rivals.delivered),
        }
    }

    fn consider(&mut self, contest: &Contest<'_>, site: &ActorView, row: u32, good: u32) {
        let config = contest.config;
        let profiles = contest.profiles;
        let rival = Trader::at(contest.actors, contest.firms, row);
        if profiles.at(Ref::new(row)).kind().bits() == good
            && row != site.id().row()
            && distributor(&rival.actor)
            && eligibility::operating(&rival.actor)
        {
            let ask = pricing::posted_price(profiles, &rival, good);
            let site_at = profiles.at(Ref::beside(site.id())).location();
            let distance = site_at.distance(&profiles.at(Ref::new(row)).location());
            let stocked = !equal(rival.actor.inventory(each_good(good)), zero());
            if ask > 0 && stocked && distance <= config.search_radius {
                let landed = ask + cartage::trip_rate(config, good, distance);
                self.delivered = min(landed, self.delivered);
                self.count += 1;
            }
        }
    }
}
