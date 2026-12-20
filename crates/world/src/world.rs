use super::{
    clock::Clock,
    commerce::portfolios,
    configuration::{Configuration, EconomyTerms},
    host::fault_kinds,
    profiles::ProfileSource,
    tables::{Actor, Firm, LandCell, LaterActor, Nation, Rings, TradeCell, extents},
    transport::rail::{Network, Terminal},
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
    pub config: Configuration,
    pub balances: Vec<Plot>,
}

pub struct World {
    pub scenario: Scenario,
    pub metadata: State,
    pub clock: Clock,
    pub core: CoreWorld,
    config: Arc<Configuration>,
    audited: Arc<Configuration>,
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
            config,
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
        config
            .quotes()
            .into_iter()
            .for_each(|table| core.keep(table));
        portfolios::accounts(device, config.trading_firms(), &state.commercial_history)
            .into_iter()
            .for_each(|table| core.keep(table));
        let profiles = ProfileSource {
            scenario: &scenario,
            actors: &state.actors,
        };
        core.adopt([profiles.table(device)]);
        let config = Arc::new(config);
        let mut world = Self {
            clock: Clock::opening(state.day),
            metadata: state,
            scenario,
            core,
            audited: config.clone(),
            config,
        };
        world.list_rolls();
        Ok(world)
    }

    pub fn config(&self) -> &Configuration {
        &self.config
    }

    pub fn configure(&mut self, change: impl FnOnce(&mut Configuration)) {
        change(Arc::make_mut(&mut self.config));
        self.supply_terms();
    }

    pub fn reconfigure(&mut self, config: Configuration) {
        self.config = Arc::new(config);
        self.list_rolls();
    }

    fn list_rolls(&mut self) {
        let config = self.config.clone();
        let device = self.core.device.clone();
        self.core.adopt(config.rolls().chain([
            TableStore::numbered::<LaterActor>(
                &device,
                (config.actors - config.first_firm) as usize,
            ),
            TableStore::numbered::<Nation>(&device, 1),
            TableStore::numbered::<TradeCell>(&device, config.trading.cells() as usize),
            TableStore::numbered::<LandCell>(&device, config.land.cells() as usize),
        ]));
        if let Some(rail) = &config.transport.rail {
            self.keep_service(rail);
        }
        self.supply_terms();
    }

    fn keep_service(&mut self, rail: &Network) {
        rail.service().into_iter().for_each(|table| {
            if !self.core.holds(table) {
                self.core.keep(table.clone());
            }
        });
        let actors = self.config.actors as usize;
        match self.core.tables.contains_key(Terminal::NAME) {
            true => self.core.grow([Growth::to::<Terminal>(actors)]),
            false => {
                let terminals = Network::terminals(&self.core.device, actors);
                self.core.keep(terminals);
            }
        }
    }

    fn supply_terms(&mut self) {
        let config = self.config.clone();
        self.core.tune(config.towns.terms());
        self.core.supply::<EconomyTerms>(move || config.launch());
        if let Some(rail) = &self.config.transport.rail {
            self.core.tune(rail.terms());
        }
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
        self.audited = self.config.clone();
        self.core.device.sync()
    }

    pub fn rewind(&mut self) -> Result<()> {
        self.core.rewind();
        self.clock.rewind();
        self.config = self.audited.clone();
        let legislation = self.metadata.legislation;
        let discovery = self.metadata.shop_discovery;
        self.configure(|config| {
            config.legislation = legislation;
            config.shop_discovery = discovery.per_mille();
        });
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
        let words = self.state_words(values);
        self.core
            .device
            .write(&self.core.table(Actor::NAME).buffer, &words);
        self.core.wrote_store::<Actor>();
    }

    pub fn set_shop_discovery(&mut self, discovery: ShopDiscovery) {
        self.metadata.shop_discovery = discovery;
        self.configure(|config| config.shop_discovery = discovery.per_mille());
    }

    pub fn legislation(&self) -> Legislation {
        self.metadata.bill.unwrap_or(self.metadata.legislation)
    }

    pub fn enact(&mut self, legislation: Legislation) {
        self.metadata.bill = (legislation != self.metadata.legislation).then_some(legislation);
    }

    pub fn open_session(&mut self) {
        let legislation = self.legislation();
        self.configure(|config| config.legislation = legislation);
    }

    pub fn close_session(&mut self) {
        self.metadata.legislation = self.config.legislation;
        self.metadata.bill = None;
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
