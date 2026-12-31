use super::eligibility::{Marketplace, Stock, Trader, makes, opened};
use crate::*;
use bad_econ_core::{Device, gpu::random::mix};
use bad_econ_core::{
    bundle,
    gift::Give,
    model,
    schedule::{Schedule, Series},
    system::{Clock, RowId},
    table::{At, Flags, Reading, Ref, Unique},
    world::TableStore,
};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{
    business::merchant,
    location::Location,
    sidelines::sells_handmade,
    stock::each_good,
    subsystem::{Hosted, Placed, Slot},
    tables::{
        Actor, ActorView, Actors, Bulletin, BulletinRow, BulletinView, Bulletins, Consultation,
        Consultations, Dealings, EachGood, Firms, LocalMarketView, LocalMarkets, Settlement,
        Settlements, SourcingRow, dealing, local_market,
    },
    towns::{HomeTowns, Stop},
};

const MEMORY_DAYS: u32 = 30;
const NEIGHBOURS: u32 = 4;
const GOSSIP_STREAM: u32 = 0x4e45_5753;

pub use bad_econ_world::tables::{Sourcing, Sourcings};

pub fn sourcings(device: &Device, actors: usize, first_firm: usize) -> TableStore {
    TableStore::cleared::<Sourcing>(device, actors - first_firm).from_row(first_firm)
}

#[calculation]
pub(super) fn note_supplier(
    config: &EconomyConfig,
    sourcings: &Sourcings,
    buyer: Unique<Actor>,
    supplier: u32,
    good: u32,
) {
    if buyer.row() >= config.first_firm {
        sourcings
            .claim_of(buyer)
            .set_supplier(each_good(good), supplier + 1);
    }
}

pub fn schedule_news<C: Hosted>(schedule: &mut Schedule<C>) {
    schedule
        .stage("survey_sellers", survey_sellers)
        .within(Phase::ProvisionPurchase, Slot::Close);
    schedule
        .stage("carry_news", Series::of(record_dealings).then(hear_news))
        .within(Phase::ProvisionPurchase, Slot::Close);
}

#[model(Actor)]
fn survey_sellers(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    homes: HomeTowns,
    mut rivals: Give<local_market::rivals>,
    mut sellers: Give<local_market::sellers>,
    mut asking: Give<local_market::asking>,
) {
    let profile = profiles.at(Ref::new(id.row));
    let shopkeeping = const { config.store_network == StoreNetwork::Separate };
    if !(shopkeeping && profile.kind().is_household()) {
        let market = Marketplace::new(&tables, &config, &profiles);
        let trader = Trader::at(&actors, &firms, id.row);
        let town = homes.of(profile.location());
        let open = opened(&market, &trader);
        for good in 1..const { Good::COUNT as u32 + 1 } {
            let stock = Stock::new(&market, &trader, good);
            let at = homes.market(town, good);
            let handmade = sells_handmade(&profiles, &trader.actor, good);
            let trades = !handmade && (stock.offered || makes(&market, &trader, good));
            if trades {
                rivals.give(at, 1u32);
            }
            if (trades || handmade) && open {
                sellers.give(at, 1u32);
                asking.give(at, ticks(stock.quote, 0));
            }
        }
    }
}

#[model]
fn record_dealings(
    sourcing: &Sourcing,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    homes: HomeTowns,
    mut dealings: Give<dealing::partners>,
) {
    let firm = config.first_firm + sourcing.id().row();
    let home = homes.of(profiles.at(Ref::new(firm)).location());
    for good in 1..const { Good::COUNT as u32 + 1 } {
        let supplier = sourcing.supplier[each_good(good)];
        if supplier > 0 {
            let away = homes.of(profiles.at(Ref::new(supplier - 1)).location());
            if away != home {
                note_partner(&homes, &mut dealings, home, away);
                note_partner(&homes, &mut dealings, away, home);
            }
        }
    }
}

#[calculation]
fn note_partner(homes: &HomeTowns, dealings: &mut Give<dealing::partners>, home: u32, away: u32) {
    dealings.give(
        homes.page(home, away / const { Flags::COUNT }),
        Flags::only(away % const { Flags::COUNT }),
    );
}

#[model]
fn hear_news(
    bulletin: &mut Bulletin,
    good: At<EachGood>,
    homes: HomeTowns,
    dealings: Dealings,
    markets: LocalMarkets,
    settlements: Settlements,
    clock: Clock,
) {
    let home = bulletin.id().row();
    let report = Report {
        good: good.index() + 1,
        day: clock.day(),
    };
    if dealt(
        &homes,
        &dealings,
        home,
        homes.at(bulletin.shortage_at[good]),
    ) {
        bulletin.shortage_seen[good] = 0u32;
    }
    if dealt(&homes, &dealings, home, homes.at(bulletin.seller_at[good])) {
        bulletin.seller_seen[good] = 0u32;
    }
    report.spread(&homes, &markets, &settlements, home, &mut bulletin);
    for page in 0..homes.pages() {
        let mut partners = dealings.at(homes.page(home, page)).partners();
        while !partners.is_empty() {
            let away = page * const { Flags::COUNT } + partners.take_first();
            report.spread(&homes, &markets, &settlements, away, &mut bulletin);
        }
    }
}

#[calculation]
fn dealt(homes: &HomeTowns, dealings: &Dealings, home: u32, away: u32) -> bool {
    let page = homes.page(home, away / const { Flags::COUNT });
    home == away
        || dealings
            .at(page)
            .partners()
            .has(away % const { Flags::COUNT })
}

#[value]
struct Report {
    good: u32,
    day: u32,
}

#[calculation]
impl Report {
    fn spread(
        &self,
        homes: &HomeTowns,
        markets: &LocalMarkets,
        settlements: &Settlements,
        source: u32,
        bulletin: &mut BulletinRow,
    ) {
        let at = each_good(self.good);
        let market = markets.at(homes.market(source, self.good));
        let seat = settlements.at(Ref::<Settlement>::new(source)).seat().row();
        let missing = select(market.rivals() == 0, market.unserved(), zero());
        if lt(
            recalled_shortage(&bulletin.view(), self.good, self.day),
            missing,
        ) {
            bulletin.shortage[at] = missing;
            bulletin.shortage_at[at] = seat;
            bulletin.shortage_seen[at] = dated(self.day);
        }
        let seller = Supplier::posted(&market);
        if seller.beats(&Supplier::recalled(&bulletin.view(), self.good, self.day)) {
            bulletin.price[at] = seller.price;
            bulletin.seller_at[at] = seat;
            bulletin.seller_seen[at] = dated(self.day);
        }
    }
}

#[calculation]
fn dated(day: u32) -> u32 {
    day + 1
}

#[calculation]
fn freshness(seen: u32, day: u32) -> u32 {
    let age = dated(day) - min(dated(day), seen);
    let left = const { MEMORY_DAYS } - min(age, const { MEMORY_DAYS });
    select(seen == 0, 0u32, left)
}

#[calculation]
fn recalled_shortage(bulletin: &BulletinView, good: u32, day: u32) -> Ticks {
    let at = each_good(good);
    ratio_fixed(
        bulletin.shortage[at],
        freshness(bulletin.shortage_seen[at], day),
        const { MEMORY_DAYS },
    )
    .value
}

#[value]
pub struct Supplier {
    pub known: bool,
    pub price: u32,
}

#[calculation]
impl Supplier {
    fn posted(market: &LocalMarketView) -> Supplier {
        let average = divide(market.asking, max(market.sellers, 1));
        Supplier {
            known: market.sellers > 0,
            price: average.extract(LOW_WORD),
        }
    }

    fn recalled(bulletin: &BulletinView, good: u32, day: u32) -> Supplier {
        let known = freshness(bulletin.seller_seen[each_good(good)], day) > 0;
        Supplier {
            known,
            price: select(known, bulletin.price[each_good(good)], 0u32),
        }
    }

    fn beats(&self, rival: &Supplier) -> bool {
        let cheaper = self.price > 0 && (rival.price == 0 || self.price < rival.price);
        self.known && (!rival.known || cheaper)
    }
}

#[bundle]
pub struct Board {
    homes: HomeTowns,
    bulletins: Bulletins,
}

#[calculation]
impl Board {
    fn of(&self, town: u32) -> BulletinView {
        self.bulletins.at(Ref::<Bulletin>::new(town))
    }

    pub fn names_seller(&self, at: Location, #[fixed] good: Good, day: u32) -> bool {
        Supplier::recalled(&self.of(self.homes.of(at)), good_word(good), day).known
    }
}

#[bundle]
pub struct News {
    board: Board,
    settlements: Settlements,
    markets: LocalMarkets,
    consultations: Consultations,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    Family = 0,
    Trade = 1,
}
}

#[calculation]
pub fn hears_customers(actors: &Actors, person: &ActorView) -> bool {
    let employer = person.employer.extract(LOW_WORD);
    let mut trades = !equal(person.cartage_income, zero());
    if employer > 0 {
        trades = trades || merchant(&actors.at(Ref::<Actor>::new(employer - 1)));
    }
    trades
}

#[calculation]
impl Standing {
    fn of(actors: &Actors, consultations: &Consultations, person: &ActorView) -> Code<Standing> {
        let consulted = consultations.at(Ref::<Consultation>::beside(person.id()));
        Code::select(
            consulted.briefed() || hears_customers(actors, person),
            Code::<Standing>::of(Standing::Trade),
            Code::<Standing>::of(Standing::Family),
        )
    }
}

#[value]
struct Wants {
    bread: bool,
    fuel: bool,
}

#[calculation]
impl Wants {
    fn of(person: &ActorView) -> Wants {
        Wants {
            bread: !equal(person.shortage, zero()),
            fuel: lt(person.heating_served, person.heating_need),
        }
    }

    fn include(&self, good: u32) -> bool {
        let fuel = good == good_word(Good::Coal) || good == good_word(Good::Wood);
        (fuel && self.fuel) || (good == good_word(Good::Bread) && self.bread)
    }
}

#[value]
pub struct Hearsay<'a> {
    news: &'a News,
    standing: Code<Standing>,
    wants: Wants,
    listener: u32,
    town: u32,
    patch: u32,
    day: u32,
}

#[calculation]
impl<'a> Hearsay<'a> {
    pub fn of(
        news: &'a News,
        actors: &Actors,
        person: &ActorView,
        at: Location,
        day: u32,
    ) -> Hearsay<'a> {
        Hearsay::<'a> {
            news,
            standing: Standing::of(actors, &news.consultations, person),
            wants: Wants::of(person),
            listener: person.id().row(),
            town: news.board.homes.of(at),
            patch: news.board.homes.patch(at),
            day,
        }
    }

    fn local(&self, good: u32) -> LocalMarketView {
        self.news
            .markets
            .at(self.news.board.homes.market(self.town, good))
    }

    fn draw(&self, stream: u32) -> u32 {
        mix(self.listener ^ mix(self.day ^ mix(stream ^ const { GOSSIP_STREAM })))
    }

    pub fn supplier(&self, good: u32) -> Supplier {
        let trades = self.standing.is(Standing::Trade);
        let seen = Supplier::posted(&self.local(good));
        let heard = Supplier::recalled(&self.news.board.of(self.town), good, self.day);
        Supplier {
            known: select(trades, heard.known, seen.known),
            price: select(trades, heard.price, seen.price),
        }
    }

    pub fn shortage(&self, good: u32) -> Ticks {
        if self.standing.is(Standing::Trade) {
            recalled_shortage(&self.news.board.of(self.town), good, self.day)
        } else {
            self.asked_around(good)
        }
    }

    fn asked_around(&self, good: u32) -> Ticks {
        let market = self.local(good);
        let seekers = market.seekers();
        let mut shortage = zero();
        if seekers > 0 && market.rivals() == 0 {
            let residents = self
                .news
                .settlements
                .at(Ref::<Settlement>::new(self.town))
                .residents();
            let salt = self.draw(good);
            let mut lacking = self.wants.include(good) as u32;
            for neighbour in 0..const { NEIGHBOURS } {
                let drawn = (mix(neighbour ^ salt) as u64) * (residents as u64);
                lacking += (((drawn >> 32u64) as u32) < seekers) as u32;
            }
            let each = divide(market.unserved(), seekers);
            shortage = ratio_fixed(
                times(each, residents).value,
                lacking,
                const { NEIGHBOURS + 1 },
            )
            .value;
        }
        shortage
    }

    pub fn outing(&self) -> u32 {
        let good = each_good(self.draw(0u32) % const { Good::COUNT as u32 } + 1);
        let bulletin = self.news.board.of(self.town);
        let heard = self.standing.is(Standing::Trade)
            && freshness(bulletin.seller_seen(good), self.day) > 0;
        select(heard, bulletin.seller_at(good), self.patch)
    }

    pub fn stop(&self, patch: u32, stop: u32) -> Stop {
        self.news
            .board
            .homes
            .stop(patch, (self.draw(1u32) + stop) % const { Stop::ALL })
    }
}
