use crate::market::eligibility::Trader;
use crate::*;
use bad_econ_core::{
    list::{List, Listing, Packed},
    model, record,
    system::Clock,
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

#[model(Firm)]
fn compare_rivals(
    row: &Actor,
    retail: &mut Firm,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    offers: Packed<RivalOffers>,
    clock: Clock,
) {
    let site = row.view();
    let profile = profiles.at(Ref::beside(site.id()));
    let turn = clock.day() + profile.sequence();
    if !profile.kind().is_household()
        && merchant(&site)
        && turn.is_multiple_of(const { MerchantSite::MARGIN_REVIEW_DAYS })
    {
        let cheapest = offers
            .iter()
            .filter(|offer| offer.seller != site.id().row())
            .group_by(|offer| offer.good, Good::COUNT + 1)
            .min_by(|offer| offer.landed(&config, &profile.location()));
        for good in 1..const { Good::COUNT as u32 } + 1 {
            let delivered = cheapest.at(good).key;
            retail.retail_rival[each_good(good)] =
                ticks(select(delivered < u32::MAX, delivered, 0u32), 0);
        }
    }
}

#[calculation]
impl RivalOffer {
    fn landed(&self, config: &EconomyConfig, site: &Location) -> u32 {
        let distance = site.distance(&Location {
            x: self.x,
            y: self.y,
        });
        let mut price = const { u32::MAX };
        if distance <= config.search_radius {
            price = self.ask + cartage::trip_rate(config, self.good, distance);
        }
        price
    }
}
