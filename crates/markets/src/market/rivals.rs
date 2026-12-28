use crate::market::eligibility::Trader;
use crate::*;
use bad_econ_core::{
    list::{List, Listing, Packed},
    record, system,
    system::{Clock, Group},
    table::{Reading, Ref},
};
use bad_econ_domain::{Good, enterprise::MerchantSite};
use bad_econ_world::{
    business::{distributor, merchant},
    stock::each_good,
    tables::{ActorRow, Firm, FirmRow},
    world::World,
};

#[record]
pub struct RivalOffer {
    seller: u32,
    good: u32,
    ask: u32,
    x: u32,
    y: u32,
}

struct RivalOffers;

impl List for RivalOffers {
    type Row = RivalOffer;
}

pub fn survey_rivals(world: &World) {
    world
        .play()
        .run(list_rival_offers)
        .pack::<RivalOffers>()
        .run(compare_rivals);
}

#[system(over = Firm)]
fn list_rival_offers(
    row: ActorRow,
    retail: FirmRow,
    profiles: Profiles<Reading>,
    mut offers: Listing<RivalOffers>,
) {
    let seller = Trader::new(row.view(), retail.view());
    let profile = profiles.at(Ref::beside(seller.actor.id()));
    let good = profile.kind().bits();
    if good > 0 && distributor(&seller.actor) && eligibility::operating(&seller.actor) {
        let ask = pricing::posted_price(&profiles, &seller, good);
        let place = profile.location();
        if ask > 0 && !equal(seller.actor.inventory(each_good(good)), zero()) {
            offers.list(RivalOffer {
                seller: seller.row(),
                good,
                ask,
                x: place.x,
                y: place.y,
            });
        }
    }
}

#[system(over = Firm, lanes = Plane)]
fn compare_rivals(
    row: ActorRow,
    mut retail: FirmRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    offers: Packed<RivalOffers>,
    clock: Clock,
    group: Group,
) {
    let site = row.view();
    let profile = profiles.at(Ref::beside(site.id()));
    let turn = clock.day() + profile.sequence();
    if !profile.kind().is_household()
        && merchant(&site)
        && turn.is_multiple_of(comptime!(MerchantSite::MARGIN_REVIEW_DAYS))
    {
        let mut rivals = Rivals::unseen();
        let mut slot = group.lane();
        while slot < offers.count() {
            let offer = offers.at(slot);
            if offer.seller != site.id().row() {
                rivals.consider(&config, &profile.location(), &offer);
            }
            slot += group.width();
        }
        for good in 1..comptime!(Good::COUNT as u32) + 1 {
            let delivered = group.minimum(rivals.delivered[good as usize]);
            if group.leader() {
                let contested = delivered < u32::MAX;
                retail.set_retail_rival(
                    each_good(good),
                    ticks(select(contested, delivered, 0u32), 0),
                );
            }
        }
    }
}

#[derive(CubeType)]
struct Rivals {
    delivered: Array<u32>,
}

#[cube]
impl Rivals {
    fn unseen() -> Rivals {
        let mut rivals = Rivals {
            delivered: Array::<u32>::new(comptime!(Good::COUNT + 1)),
        };
        for good in 0..comptime!(Good::COUNT + 1) {
            rivals.delivered[good] = u32::MAX;
        }
        rivals
    }

    fn consider(&mut self, config: &EconomyConfig, site: &Location, offer: &RivalOffer) {
        let distance = site.distance(&Location {
            x: offer.x,
            y: offer.y,
        });
        if distance <= config.search_radius {
            let landed = offer.ask + cartage::trip_rate(config, offer.good, distance);
            let held = self.delivered[offer.good as usize];
            self.delivered[offer.good as usize] = min(landed, held);
        }
    }
}
