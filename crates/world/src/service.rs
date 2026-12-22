use crate::business::PriceQuote;
use crate::configuration::SERVICE_QUOTES_START;
use crate::tables::{ActorRow, ActorView, MarketTerm, MarketTerms, Provider, ProviderMirror};
use crate::*;
use bad_econ_compute::Device;
use bad_econ_core::{
    table::{Ref, Unique},
    world::TableStore,
};
pub use bad_econ_domain::service::Service;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provision {
    Construction,
    Haulage,
    Tools,
}

impl Provision {
    const ALL: [Self; 3] = [Self::Construction, Self::Haulage, Self::Tools];

    fn good(self) -> Good {
        match self {
            Self::Construction => Service::Construction.provider(),
            Self::Haulage => Service::Haulage.provider(),
            Self::Tools => Good::Tools,
        }
    }
}

pub fn providers(device: &Device) -> TableStore {
    TableStore::filled::<Provider, ProviderMirror, _>(
        device,
        Provision::ALL,
        |providers, row, provision| providers.set_good(row, provision.good() as u32),
    )
}

pub const fn quote_word(service: Service) -> usize {
    SERVICE_QUOTES_START + service as usize
}

#[cube]
fn quote_index(#[comptime] service: Service) -> u32 {
    comptime!(quote_word(service) as u32)
}

#[cube]
pub fn going_price(config: &EconomyConfig, #[comptime] service: Service) -> u32 {
    config.market.at(Ref::new(quote_index(service))).value()
}

#[cube]
pub fn nominal_fare(config: &EconomyConfig) -> u32 {
    config.cart_minutes * 3 / 2 * config.starting_wage
}

#[cube]
pub fn unfunded_freight(config: &EconomyConfig, client: &ActorView) -> Ticks {
    let escrow = client.delivery_escrow();
    let nominal = plus(escrow, client.cartage_payable()).value;
    let going = CheckedTicks::ceiling_ratio(
        nominal,
        going_price(config, comptime!(Service::Haulage)),
        max(nominal_fare(config), 1),
    )
    .value;
    positive(going, escrow)
}

#[cube]
pub fn post_going_price(terms: &MarketTerms, #[comptime] service: Service, price: u32) {
    let row = Ref::<MarketTerm>::new(quote_index(service));
    let mut quote = terms.claim(Unique::<MarketTerm>::assume(row));
    quote.set_value(price);
}

#[derive(CubeType)]
pub struct ServiceBook {
    pub offered: Ticks,
    pub served: Ticks,
    pub turned_away: Ticks,
}

#[cube]
impl ServiceBook {
    pub fn new(offered: Ticks, served: Ticks, turned_away: Ticks) -> Self {
        ServiceBook {
            offered,
            served,
            turned_away,
        }
    }

    pub fn requested(&self, control: &mut [u32]) -> Ticks {
        plus(self.served, self.turned_away).record(control)
    }

    pub fn price_index(&self, response: u32) -> u32 {
        let requested = plus(self.served, self.turned_away).value;
        let idle = positive(self.offered, self.served);
        let shortage = fraction_index(self.turned_away, maximum(requested, ticks(1, 0))) * response
            / POLICY_SCALE;
        let slack =
            fraction_index(idle, maximum(self.offered, ticks(1, 0))) * response / POLICY_SCALE;
        select(
            equal(self.turned_away, zero()),
            PRICE_INDEX_LIMIT - slack,
            PRICE_INDEX_LIMIT + shortage,
        )
    }

    pub fn reprice(
        &self,
        tables: &MarketTables,
        config: &EconomyConfig,
        provider: &mut ActorRow,
        control: &mut [u32],
    ) {
        let index = self.price_index(config.price_response);
        PriceQuote::of(&provider.view()).adjust(
            config,
            provider,
            tables.multiplier(index),
            control,
        );
    }
}
