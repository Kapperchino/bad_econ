use crate::market::eligibility::Trader;
use crate::*;
use bad_econ_core::{
    list::{List, Listing, Packed},
    model, record,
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

#[model(Firm)]
fn list_rival_offers(
    row: &Actor,
    retail: &Firm,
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

#[model(Firm, together)]
fn compare_rivals(
    row: &Actor,
    retail: &mut Firm,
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
        && turn.is_multiple_of(const { MerchantSite::MARGIN_REVIEW_DAYS })
    {
        let mut rivals = Rivals::unseen();
        for slot in group.split(0u32, offers.count()) {
            let offer = offers.at(slot);
            if offer.seller != site.id().row() {
                rivals.consider(&config, &profile.location(), &offer);
            }
        }
        for good in 1..const { Good::COUNT as u32 } + 1 {
            let delivered = group.minimum(rivals.delivered[good as usize]);
            if group.leader() {
                let contested = delivered < u32::MAX;
                retail.retail_rival[each_good(good)] = ticks(select(contested, delivered, 0u32), 0);
            }
        }
    }
}

#[value]
struct Rivals {
    delivered: Scratch<u32>,
}

#[calculation]
impl Rivals {
    fn unseen() -> Rivals {
        Rivals {
            delivered: filled::<u32>(u32::MAX, const { Good::COUNT + 1 }),
        }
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
