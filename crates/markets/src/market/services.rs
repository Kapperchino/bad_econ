use crate::*;
use bad_econ_core::{
    schedule::{Schedule, Series},
    system,
    system::Group,
    table::{At, Ref},
};
use bad_econ_domain::enterprise::{EnterpriseModel, EnterpriseState};
use bad_econ_world::{
    configuration::post_tools_quote,
    host::{Books, Control},
    service::{Provision, Service, ServiceBook, post_going_price},
    subsystem::{Hosted, Placed, Slot},
    tables::{
        GoodPrice, GoodPrices, MarketTerms, Nation, Provider, ProviderRow, Providers, Stretch,
    },
    world::World,
};

#[cube]
pub fn construction_book(ledger: &Ledger<'_>, builder: u32) -> ServiceBook {
    ServiceBook::new(
        ledger.value(Field::FinishedToday, builder),
        ledger.value(Field::Sales, builder),
        ledger.value(Field::Unfilled, builder),
    )
}

#[derive(CubeType)]
struct Quotes {
    lowest: u32,
    value: Ticks,
    orders: Ticks,
}

#[cube]
impl Quotes {
    fn none() -> Quotes {
        Quotes {
            lowest: max_word(),
            value: zero(),
            orders: zero(),
        }
    }

    fn add(&mut self, other: &Quotes, control: &mut [u32]) {
        self.lowest = min(self.lowest, other.lowest);
        self.value = plus(self.value, other.value).record(control);
        self.orders = plus(self.orders, other.orders).record(control);
    }

    fn offer(ledger: &Ledger<'_>, firm: u32, control: &mut [u32]) -> Quotes {
        let price = ledger.number(Field::Price, firm);
        let orders = ledger.value(Field::Demand, firm);
        Quotes {
            lowest: price,
            value: times(orders, price).record(control),
            orders,
        }
    }

    fn of(providers: &Providers, #[comptime] provision: Provision, control: &mut [u32]) -> Quotes {
        let provider = providers.at(Ref::<Provider>::new(comptime!(provision as u32)));
        let mut quotes = Quotes::none();
        for stretch in 0..comptime!(Stretch::ALL) {
            let stretch = At::<Stretch>::new(stretch);
            quotes.add(
                &Quotes {
                    lowest: provider.lowest(stretch),
                    value: provider.value(stretch),
                    orders: provider.orders(stretch),
                },
                control,
            );
        }
        quotes
    }

    fn going_price(&self, unquoted: u32, control: &mut [u32]) -> u32 {
        let scale = comptime!(PRICE_LIMIT + 1);
        let average = bounded_product_ratio(
            self.value,
            ticks(scale, 0),
            times(maximum(self.orders, ticks(1, 0)), scale).record(control),
        )
        .extract(LOW_WORD);
        select(
            equal(self.orders, zero()),
            select(self.lowest == max_word(), unquoted, self.lowest),
            average,
        )
    }
}

#[cube]
fn offers_service(ledger: &Ledger<'_>, firm: u32) -> bool {
    ledger
        .code::<EnterpriseModel>(firm)
        .is(EnterpriseModel::Producer)
        && ledger
            .code::<EnterpriseState>(firm)
            .is(EnterpriseState::Operating)
}

#[system(over = Provider, per = Stretch, lanes = Workgroup)]
fn survey_providers(
    mut provider: ProviderRow,
    stretch: At<Stretch>,
    books: Books,
    mut control: Control,
    group: Group,
) {
    let EconomyView { ledger, profiles } = EconomyView::of(&books);
    let config = ledger.config;
    let length = ceildiv(config.actors - config.first_firm, comptime!(Stretch::ALL));
    let first = min(config.first_firm + stretch.index() * length, config.actors);
    let mut quotes = Quotes::none();
    for firm in group.split(first, min(first + length, config.actors)) {
        if profiles.at(Ref::new(firm)).kind().bits() == provider.good()
            && offers_service(&ledger, firm)
        {
            let offer = Quotes::offer(&ledger, firm, &mut control.words);
            quotes.add(&offer, &mut control.words);
        }
    }
    let lowest = group.minimum(quotes.lowest);
    let value = group.total(quotes.value).record(&mut control.words);
    let orders = group.total(quotes.orders).record(&mut control.words);
    if group.leader() {
        provider.set_lowest(stretch, lowest);
        provider.set_value(stretch, value);
        provider.set_orders(stretch, orders);
    }
}

#[system(over = Nation)]
fn quote_services(
    books: Books,
    mut terms: MarketTerms,
    mut prices: GoodPrices,
    mut control: Control,
    providers: Providers,
) {
    let config = &books.config;
    let control = &mut control.words;
    let construction = Quotes::of(&providers, comptime!(Provision::Construction), control);
    let haulage = Quotes::of(&providers, comptime!(Provision::Haulage), control);
    let tools = Quotes::of(&providers, comptime!(Provision::Tools), control);
    let opening = prices
        .at(Ref::<GoodPrice>::new(comptime!(
            Good::Construction.index() as u32
        )))
        .price();
    let minutes = config.starting_wage * config.cart_minutes * 3 / 2;
    post_going_price(
        &terms,
        comptime!(Service::Construction),
        construction.going_price(opening, control),
    );
    post_going_price(
        &terms,
        comptime!(Service::Haulage),
        haulage.going_price(minutes, control),
    );
    post_tools_quote(&prices, tools.lowest);
}

pub fn refresh(world: &World) {
    world.play().run(survey_providers).run(quote_services);
}

pub fn schedule_quotes<C: Hosted>(schedule: &mut Schedule<C>, phase: Phase) {
    schedule
        .stage(
            "quote_services",
            Series::of(survey_providers).then(quote_services),
        )
        .within(phase, Slot::Prepare);
}
