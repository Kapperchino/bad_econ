use crate::*;
use bad_econ_core::fault;
use bad_econ_core::{
    model,
    schedule::{Schedule, Series},
    table::{At, Ref},
};
use bad_econ_domain::enterprise::EnterpriseModel;
use bad_econ_world::{
    configuration::post_tools_quote,
    service::{Provision, Service, ServiceBook, nominal_fare, post_going_price},
    subsystem::{Hosted, Placed, Slot},
    tables::{
        Actor, ActorView, Actors, GoodPrice, GoodPrices, MarketTerms, Nation, Provider,
        ProviderRow, Providers, Stretch,
    },
    world::World,
};

#[calculation]
pub fn construction_book(builder: &ActorView) -> ServiceBook {
    ServiceBook::new(builder.finished_today, builder.sales, builder.unfilled)
}

#[value]
#[aggregate]
struct Quotes {
    #[minimum]
    lowest: u32,
    value: Ticks,
    orders: Ticks,
}

#[calculation]
impl Quotes {
    fn none() -> Quotes {
        Quotes {
            lowest: max_word(),
            value: zero(),
            orders: zero(),
        }
    }

    fn add(&mut self, other: &Quotes) {
        self.lowest = min(self.lowest, other.lowest);
        self.value = fault::checked(plus(self.value, other.value));
        self.orders = fault::checked(plus(self.orders, other.orders));
    }

    fn offer(firm: &ActorView) -> Quotes {
        let price = firm.price.extract(LOW_WORD);
        let orders = firm.demand;
        Quotes {
            lowest: price,
            value: fault::checked(times(orders, price)),
            orders,
        }
    }

    fn survey(
        first: u32,
        past: u32,
        good: u32,
        profiles: &Profiles<Reading>,
        actors: &Actors,
    ) -> Quotes {
        (first..past).reduce(Quotes::none(), |quotes, firm| {
            let seller = actors.at(Ref::<Actor>::new(firm));
            if profiles.at(Ref::beside(seller.id())).kind().bits() == good
                && offers_service(&seller)
            {
                let offer = Quotes::offer(&seller);
                quotes.add(&offer);
            }
        })
    }

    fn of(providers: &Providers, #[fixed] provision: Provision) -> Quotes {
        let provider = providers.at(Ref::<Provider>::new(const { provision as u32 }));
        let mut quotes = Quotes::none();
        for stretch in 0..const { Stretch::ALL } {
            let stretch = At::<Stretch>::new(stretch);
            quotes.add(&Quotes {
                lowest: provider.lowest(stretch),
                value: provider.value(stretch),
                orders: provider.orders(stretch),
            });
        }
        quotes
    }

    fn going_price(&self, unquoted: u32) -> u32 {
        let scale = const { PRICE_LIMIT + 1 };
        let average = bounded_product_ratio(
            self.value,
            ticks(scale, 0),
            fault::checked(times(maximum(self.orders, ticks(1, 0)), scale)),
        )
        .extract(LOW_WORD);
        select(
            equal(self.orders, zero()),
            select(self.lowest == max_word(), unquoted, self.lowest),
            average,
        )
    }
    #[model]
    fn survey_providers(
        provider: &mut Provider,
        stretch: At<Stretch>,
        config: EconomyConfig,
        profiles: Profiles<Reading>,
        actors: Actors,
    ) {
        let length = ceildiv(config.actors - config.first_firm, const { Stretch::ALL });
        let first = min(config.first_firm + stretch.index() * length, config.actors);
        let past = min(first + length, config.actors);
        let quotes = Self::survey(first, past, provider.good, &profiles, &actors);
        provider.lowest[stretch] = quotes.lowest;
        provider.value[stretch] = quotes.value;
        provider.orders[stretch] = quotes.orders;
    }
}

#[calculation]
fn offers_service(firm: &ActorView) -> bool {
    firm.code::<EnterpriseModel>().is(EnterpriseModel::Producer) && eligibility::operating(firm)
}

#[model(Nation)]
fn quote_services(
    config: EconomyConfig,
    mut terms: MarketTerms,
    mut prices: GoodPrices,
    providers: Providers,
) {
    let construction = Quotes::of(&providers, const { Provision::Construction });
    let haulage = Quotes::of(&providers, const { Provision::Haulage });
    let tools = Quotes::of(&providers, const { Provision::Tools });
    let opening = prices
        .live(Ref::<GoodPrice>::new(
            const { Good::Construction.index() as u32 },
        ))
        .price();
    post_going_price(
        &terms,
        const { Service::Construction },
        construction.going_price(opening),
    );
    post_going_price(
        &terms,
        const { Service::Haulage },
        haulage.going_price(nominal_fare(&config)),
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
