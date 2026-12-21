use super::{
    clock::Clock,
    commerce::portfolios,
    configuration::{Configuration, Configured, EconomyTerms},
    host::fault_kinds,
    profiles::ProfileSource,
    tables::{
        Actor, Contact, Firm, LandCell, Nation, Portfolio, RingMark, Rings, TradeCell, extents,
    },
    transport::{
        RouteAvailability,
        rail::{Network, Terminal},
    },
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    storage::{
        flags::CONTROL_WORDS,
        layout::{TICK_WORDS, decode},
    },
};
use bad_econ_core::{
    system::Moment,
    table::TableName,
    world::{Growth, Hosting, Plot, Store, TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::{
    ColumnIndex, Legislation, Scenario, ShopDiscovery, State,
    network::{ColumnReader, PortfolioReader},
};
use std::{
    ops::{Deref, DerefMut, Range},
    sync::Arc,
};

pub struct Opening {
    pub scenario: Scenario,
    pub state: State,
    pub config: Configured,
    pub balances: Vec<Plot>,
}

pub struct World {
    pub scenario: Scenario,
    pub metadata: Arc<State>,
    pub clock: Clock,
    core: CoreWorld,
    config: Arc<Configuration>,
    audited: Audited,
}

struct Audited {
    metadata: Arc<State>,
    config: Arc<Configuration>,
}

#[derive(Clone, Copy, PartialEq)]
struct Settings {
    legislation: Legislation,
    bill: Option<Legislation>,
    shop_discovery: ShopDiscovery,
}

impl Settings {
    fn of(state: &State) -> Self {
        Self {
            legislation: state.legislation,
            bill: state.bill,
            shop_discovery: state.shop_discovery,
        }
    }

    fn keep(self, state: &mut Arc<State>) {
        match Self::of(state) == self {
            true => (),
            false => {
                let state = Arc::make_mut(state);
                state.legislation = self.legislation;
                state.bill = self.bill;
                state.shop_discovery = self.shop_discovery;
            }
        }
    }
}

impl Deref for World {
    type Target = CoreWorld;

    fn deref(&self) -> &CoreWorld {
        &self.core
    }
}

impl DerefMut for World {
    fn deref_mut(&mut self) -> &mut CoreWorld {
        &mut self.core
    }
}

fn kernel_day(day: u64) -> Result<u32> {
    u32::try_from(day).context("day identity capacity exhausted")
}

impl World {
    pub fn new(device: &Device, opening: Opening) -> Result<Self> {
        let Opening {
            scenario,
            mut state,
            config: Configured { config, rolls },
            balances,
        } = opening;
        let shape = config.shape();
        let rows = state.actors.len();
        let extents = extents(shape.ring, shape.fields);
        let cells = shape.store(&std::mem::take(&mut state.values), rows)?;
        let books = [
            Plot::of::<Actor>(&extents, rows).holding(shape.stride),
            Plot::of::<Firm>(&extents, rows - shape.first_firm).holding(shape.firm_rows()),
        ];
        let ledger = Store::over(
            device.tensor(bytemuck::cast_slice(&cells)),
            Actor::NAME,
            books.into_iter().chain(balances),
        );
        let mut core = CoreWorld::hosted(Hosting {
            device: device.clone(),
            moment: Moment {
                day: kernel_day(state.day)?,
                ..Moment::default()
            },
            extents,
            fault_kinds: fault_kinds(),
            faults: device.tensor(&[0; CONTROL_WORDS]),
        });
        core.keep(ledger);
        core.follow::<Rings>();
        let rail = config.transport.rail.as_ref();
        config
            .quotes(device, &scenario)
            .into_iter()
            .chain(portfolios::accounts(
                device,
                config.trading_firms(),
                &std::mem::take(&mut state.commercial_history),
            ))
            .chain(rail.into_iter().flat_map(Network::service).cloned())
            .chain(rail.map(|_| Network::terminals(device, config.actors as usize)))
            .for_each(|table| core.keep(table));
        let profiles = ProfileSource {
            scenario: &scenario,
            actors: &state.actors,
        };
        core.adopt(
            rolls
                .into_iter()
                .chain(Configuration::constants(device))
                .chain([
                    profiles.table(device),
                    config.towns.grounds.clone(),
                    TableStore::numbered::<Nation>(device, 1),
                    TableStore::numbered::<TradeCell>(device, config.trading.cells() as usize),
                    TableStore::numbered::<LandCell>(device, config.land.cells() as usize),
                ])
                .chain(rail.into_iter().flat_map(Network::geography).cloned()),
        );
        core.adopt(config.ring_marks(device));
        let config = Arc::new(config);
        let metadata = Arc::new(state);
        let mut world = Self {
            clock: Clock::opening(metadata.day),
            audited: Audited {
                metadata: metadata.clone(),
                config: config.clone(),
            },
            metadata,
            scenario,
            core,
            config,
        };
        world.supply_terms();
        Ok(world)
    }

    pub fn config(&self) -> &Configuration {
        &self.config
    }

    pub fn configure(&mut self, change: impl FnOnce(&mut Configuration)) {
        change(Arc::make_mut(&mut self.config));
        self.supply_terms();
    }

    pub fn reconfigure(&mut self, configured: Configured) {
        let Configured { config, rolls } = configured;
        let rerouted = match (&self.config.transport.rail, &config.transport.rail) {
            (Some(held), Some(rail)) if held.companies.records != rail.companies.records => {
                Some(rail.companies.clone())
            }
            _ => None,
        };
        self.core.adopt(rolls);
        rerouted.into_iter().for_each(|companies| {
            self.core.keep(companies.carriers);
            self.core.adopt([companies.rights]);
        });
        self.config = Arc::new(config);
        self.fit();
        self.supply_terms();
    }

    fn fit(&mut self) {
        let firms = portfolios::Rows::of(self.config.trading_firms());
        let growths = [
            self.grown::<Terminal>(self.config.actors as usize),
            self.grown::<RingMark>(self.config.state_stride as usize),
            self.grown::<Portfolio>(firms.accounts),
            self.grown::<Contact>(firms.contacts),
        ];
        self.core.grow(growths.into_iter().flatten());
    }

    fn grown<T: TableName>(&self, rows: usize) -> Option<Growth> {
        let held = self.core.tables.get(T::NAME);
        held.filter(|table| table.rows < rows)
            .map(|_| Growth::to::<T>(rows))
    }

    pub fn announce_routes(&mut self, availability: RouteAvailability) {
        let rail = self.config.transport.rail.as_ref();
        let changed = rail
            .filter(|rail| rail.availability != availability)
            .map(|rail| Network {
                availability,
                ..rail.clone()
            });
        changed.into_iter().for_each(|rail| {
            self.core.tune(rail.terms());
            Arc::make_mut(&mut self.config).transport.rail = Some(rail);
        });
    }

    fn supply_terms(&mut self) {
        let config = self.config.clone();
        self.core.tune(config.towns.terms());
        self.core.supply::<EconomyTerms>(move || config.launch());
        if let Some(rail) = &self.config.transport.rail {
            self.core.tune(rail.terms());
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn track_rings(&mut self) {
        let marks =
            TableStore::cleared::<RingMark>(&self.core.device, self.config.state_stride as usize);
        self.core.adopt([marks]);
    }

    pub fn aside(&self, tables: impl IntoIterator<Item = TableStore>) -> CoreWorld {
        let mut view = self.core.beside(tables);
        view.faults = self.core.device.tensor(&[0; CONTROL_WORDS]);
        view
    }

    pub fn ledger_growth(&self, actors: usize, stride: usize) -> [Growth; 2] {
        let first_firm = self.config.shape().first_firm;
        [
            Growth::to::<Actor>(actors).holding(stride),
            Growth::to::<Firm>(actors - first_firm).holding(stride - first_firm),
        ]
    }

    pub fn begin(&mut self, day: u64) -> Result<()> {
        self.core.moment.day = kernel_day(day)?;
        self.clock.day = day;
        Ok(())
    }

    pub fn save(&mut self) -> Result<()> {
        self.core.save();
        self.audited = Audited {
            metadata: self.metadata.clone(),
            config: self.config.clone(),
        };
        self.core.device.sync()
    }

    pub fn rewind(&mut self) -> Result<()> {
        self.core.rewind();
        self.clock.rewind();
        let settings = Settings::of(&self.metadata);
        self.metadata = self.audited.metadata.clone();
        settings.keep(&mut self.metadata);
        self.config = self.audited.config.clone();
        let discovery = settings.shop_discovery.per_mille();
        match (
            self.config.legislation == settings.legislation,
            self.config.shop_discovery == discovery,
        ) {
            (true, true) => (),
            _ => self.configure(|config| {
                config.legislation = settings.legislation;
                config.shop_discovery = discovery;
            }),
        }
        self.core.device.sync()
    }

    pub fn read_column(
        &self,
        column: impl Into<ColumnIndex>,
        rows: Range<usize>,
    ) -> Result<Vec<u64>> {
        let column = column.into();
        let shape = self.config.shape();
        let held = shape.held(column, rows.clone());
        let stored = shape
            .cell(column, held.start)
            .filter(|_| !held.is_empty())
            .map(|cell| {
                let state = &self.core.table(Actor::NAME).buffer;
                self.core
                    .device
                    .read_range(state, cell * TICK_WORDS, held.len() * TICK_WORDS)
                    .map(|words| decode(&words))
            })
            .transpose()?
            .unwrap_or_default();
        Ok(std::iter::repeat_n(0, rows.len() - stored.len())
            .chain(stored)
            .collect())
    }

    pub fn ledger(&self, version: Version) -> Result<Vec<u64>> {
        let cells = decode(&self.core.read_store::<Actor>(version)?);
        let rows = self.metadata.actors.len();
        Ok(self.config.shape().load(&cells, rows))
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn state_words(&self, values: &[u64]) -> Vec<u32> {
        let cells = self
            .config
            .shape()
            .store(values, self.metadata.actors.len())
            .expect("a storable state");
        bytemuck::cast_slice(&cells).to_vec()
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn write_state(&self, values: &[u64]) {
        self.core.overwrite::<Actor>(&self.state_words(values));
    }

    pub fn revise(&mut self, change: impl FnOnce(&mut State)) {
        change(Arc::make_mut(&mut self.metadata));
    }

    pub fn set_shop_discovery(&mut self, discovery: ShopDiscovery) {
        Settings {
            shop_discovery: discovery,
            ..Settings::of(&self.metadata)
        }
        .keep(&mut self.metadata);
        self.configure(|config| config.shop_discovery = discovery.per_mille());
    }

    pub fn legislation(&self) -> Legislation {
        self.metadata.bill.unwrap_or(self.metadata.legislation)
    }

    pub fn enact(&mut self, legislation: Legislation) {
        let held = Settings::of(&self.metadata);
        Settings {
            bill: (legislation != held.legislation).then_some(legislation),
            ..held
        }
        .keep(&mut self.metadata);
    }

    pub fn open_session(&mut self) {
        let legislation = self.legislation();
        self.configure(|config| config.legislation = legislation);
    }

    pub fn close_session(&mut self) {
        Settings {
            legislation: self.config.legislation,
            bill: None,
            ..Settings::of(&self.metadata)
        }
        .keep(&mut self.metadata);
    }
}

impl ColumnReader for &World {
    fn column(&mut self, column: ColumnIndex, rows: Range<usize>) -> Result<Vec<u64>> {
        self.read_column(column, rows)
    }
}

impl PortfolioReader for &World {
    fn portfolios(&mut self) -> Result<Vec<u32>> {
        portfolios::history(&self.core, Version::Live)
    }
}
