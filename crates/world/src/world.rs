use super::{
    chapters,
    clock::Clock,
    commerce::portfolios,
    configuration::{Configuration, Configured, EconomyTerms},
    crews,
    host::fault_kinds,
    ledger::{LedgerMap, ledger_plots},
    profiles::ProfileSource,
    purses,
    tables::{
        Actor, Chapter, Contact, Crew, Firm, LedgerCell, Nation, Portfolio, Purse, RingMark,
        TradeCell, actor, crew, extents,
    },
    transport::{
        NetworkActivity,
        rail::{Network, Terminal},
    },
};
use anyhow::{Context, Result};
use bad_econ_core::{
    Device,
    storage::{flags::CONTROL_WORDS, layout::decode},
};
use bad_econ_core::{
    system::Moment,
    table::{ColumnMarker, TableName},
    world::{
        CellCache, CellRun, Growth, Hosting, Plot, Rewound, Shortfall, Store, TableStore, Version,
        World as CoreWorld,
    },
};
use bad_econ_domain::{
    ColumnIndex, Legislation, Scenario, ShopDiscovery, State, StateValues, network::ColumnReader,
};
use std::{
    ops::{Deref, DerefMut, Range},
    sync::Arc,
};

pub struct Opening {
    pub scenario: Scenario,
    pub state: State,
    pub config: Configured,
    pub capacity: usize,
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

fn foresee_large_amounts(core: &mut CoreWorld) {
    match core.extents.whole().contains(&actor::inventory::ID) {
        true => {
            let columns = core.table(Actor::NAME).schema.columns.iter();
            core.hold_whole(&columns.map(|column| column.id).collect());
        }
        false => (),
    }
}

#[derive(Default)]
struct HouseholdGrowth {
    contracts: usize,
    occasional: usize,
}

impl HouseholdGrowth {
    fn on(scenario: &Scenario, day: u64) -> Self {
        let groups = scenario.population_rows();
        match purses::large_households(scenario) {
            false => Self::default(),
            true => Self {
                contracts: match day {
                    0 => groups.div_ceil(16),
                    _ => groups.div_ceil(128),
                },
                occasional: scenario.actors(),
            },
        }
    }

    fn anticipate(&self, core: &mut CoreWorld) {
        if self.occasional > 0 {
            core.expect_daily_rows::<crew::employer>(self.contracts);
            core.expect_daily_rows::<actor::recovering_mothers>(self.occasional);
        }
    }

    fn words(&self, scenario: &Scenario) -> usize {
        let extents = extents(scenario.layout());
        let actors = Plot::of::<Actor>(&extents, scenario.actors());
        let crews = Plot::of::<Crew>(&extents, scenario.crews(scenario.population_rows()));
        actors.growth_words::<actor::recovering_mothers>(&extents, self.occasional)
            + crews.growth_words::<crew::employer>(&extents, self.contracts)
    }
}

pub fn household_growth_words(scenario: &Scenario) -> usize {
    HouseholdGrowth::on(scenario, 0).words(scenario)
}

pub(crate) fn household_rows(actors: usize, firms: usize, groups: usize) -> usize {
    match actors - firms {
        households if households == groups => groups,
        _ => actors,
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
            capacity,
            balances,
        } = opening;
        let plots = ledger_plots(&scenario, state.actors.len(), capacity);
        let ledger = Store::laid(device, Actor::NAME, plots.into_iter().chain(balances));
        let mut core = CoreWorld::hosted(Hosting {
            device: device.clone(),
            moment: Moment {
                day: kernel_day(state.day)?,
                ..Moment::default()
            },
            extents: extents(scenario.layout()),
            fault_kinds: fault_kinds(),
            faults: device.tensor(&[0; CONTROL_WORDS]),
        });
        core.keep(ledger);
        let saved = std::mem::take(&mut state.chapters);
        let chapters = chapters::opening(device, &scenario, &state, &saved);
        let saved = std::mem::take(&mut state.crews);
        crews::open(&mut core, &scenario, &state, &saved);
        drop(saved);
        let saved = std::mem::take(&mut state.purses);
        purses::open(&mut core, &scenario, &state, &saved);
        drop(saved);
        let values = std::mem::take(&mut state.values);
        LedgerMap::record(&mut core, &values)?;
        drop(values);
        foresee_large_amounts(&mut core);
        HouseholdGrowth::on(&scenario, state.day).anticipate(&mut core);
        let rail = config.railway.as_ref();
        config
            .quotes(device, &scenario)
            .into_iter()
            .chain(portfolios::accounts(
                device,
                &config,
                &std::mem::take(&mut state.commercial_history),
            ))
            .chain(rail.into_iter().flat_map(Network::service).cloned())
            .chain(rail.map(|_| Network::terminals(device, config.actors as usize)))
            .chain(chapters)
            .chain([config
                .towns
                .bulletins(device, &std::mem::take(&mut state.news))])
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
                    TableStore::numbered::<Nation>(device, 1),
                    TableStore::numbered::<TradeCell>(device, config.trading.cells() as usize),
                ])
                .chain(config.towns.tables())
                .chain(rail.into_iter().flat_map(Network::geography).cloned()),
        );
        core.adopt(config.ring_marks(device, capacity));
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
        let rerouted = match (&self.config.railway, &config.railway) {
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
        let households = household_rows(
            self.config.actors as usize,
            self.config.shops as usize,
            self.config.first_firm as usize,
        );
        let growths = [
            self.grown::<Terminal>(self.config.actors as usize),
            self.grown::<RingMark>(self.core.table(Actor::NAME).stride),
            self.grown::<Portfolio>(firms.accounts),
            self.grown::<Contact>(firms.contacts),
            self.grown::<Chapter>(self.config.chapter_rows()),
            self.grown::<Purse>(households),
            self.grown::<Crew>(households),
        ];
        self.core.grow(growths.into_iter().flatten());
    }

    fn grown<T: TableName>(&self, rows: usize) -> Option<Growth> {
        let held = self.core.tables.get(T::NAME);
        held.filter(|table| table.rows < rows)
            .map(|_| Growth::to::<T>(rows))
    }

    pub fn announce_routes(&mut self, activity: NetworkActivity) {
        let railway = self.config.railway.as_ref();
        if railway.is_some_and(|railway| railway.activity != activity) {
            let config = Arc::make_mut(&mut self.config);
            config.railway.iter_mut().for_each(|railway| {
                railway.activity = activity;
                self.core.tune(railway.terms());
            });
        }
    }

    fn supply_terms(&mut self) {
        let config = self.config.clone();
        self.core.tune(config.towns.terms());
        self.core.supply::<EconomyTerms>(move || config.launch());
        if let Some(rail) = &self.config.railway {
            self.core.tune(rail.terms());
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn track_rings(&mut self) {
        let capacity = self.core.table(Actor::NAME).stride;
        let marks = TableStore::cleared::<RingMark>(&self.core.device, capacity);
        self.core.adopt([marks]);
    }

    pub fn aside(&self, tables: impl IntoIterator<Item = TableStore>) -> CoreWorld {
        let mut view = self.core.beside(tables);
        view.faults = self.core.device.tensor(&[0; CONTROL_WORDS]);
        view
    }

    pub fn ledger_growth(&self, actors: usize, stride: usize) -> [Growth; 2] {
        let origin = self.core.table(Firm::NAME).origin;
        [
            Growth::to::<Actor>(actors).holding(stride),
            Growth::to::<Firm>(actors - origin).holding(stride - origin),
        ]
    }

    pub fn begin(&mut self, day: u64) -> Result<()> {
        self.core.moment.day = kernel_day(day)?;
        self.clock.day = day;
        Ok(())
    }

    pub fn save(&mut self) -> Result<()> {
        self.core.save()?;
        self.audited = Audited {
            metadata: self.metadata.clone(),
            config: self.config.clone(),
        };
        self.core.device.sync()
    }

    pub fn rewind(&mut self) -> Result<Rewound> {
        let shortfall = self.core.shortfall()?;
        self.rewind_past(shortfall)
    }

    pub fn rewind_past(&mut self, shortfall: Shortfall) -> Result<Rewound> {
        let rewound = self.core.rewind_past(shortfall)?;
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
        self.core.device.sync()?;
        Ok(rewound)
    }

    pub fn read_column(
        &self,
        column: impl Into<ColumnIndex>,
        rows: Range<usize>,
    ) -> Result<Vec<u64>> {
        Ok(self.read_columns(&[column.into()], rows)?.remove(0))
    }

    pub fn read_columns(
        &self,
        columns: &[ColumnIndex],
        rows: Range<usize>,
    ) -> Result<Vec<Vec<u64>>> {
        let runs = self.column_runs(columns, &rows)?;
        Ok(Self::unpack_columns(&self.core.read_cells(&runs)?, rows))
    }

    pub fn cached_columns(
        &self,
        cache: &mut CellCache,
        columns: &[ColumnIndex],
        rows: Range<usize>,
    ) -> Result<Vec<Vec<u64>>> {
        let runs = self.column_runs(columns, &rows)?;
        Ok(Self::unpack_columns(cache.read(&self.core, &runs)?, rows))
    }

    fn column_runs(&self, columns: &[ColumnIndex], rows: &Range<usize>) -> Result<Vec<CellRun>> {
        let map = LedgerMap::of(&self.core, Version::Live)?;
        let runs = columns
            .iter()
            .map(|&column| {
                let LedgerCell { column, key } = map.cell(column);
                let origin = self.core.table(column.table).origin;
                CellRun {
                    column,
                    key,
                    rows: rows.start.saturating_sub(origin)..rows.end.saturating_sub(origin),
                }
            })
            .collect::<Vec<_>>();
        Ok(runs)
    }

    fn unpack_columns(values: &[Vec<u32>], rows: Range<usize>) -> Vec<Vec<u64>> {
        values
            .iter()
            .map(|words| {
                let stored = decode(words);
                std::iter::repeat_n(0, rows.len() - stored.len())
                    .chain(stored)
                    .collect()
            })
            .collect()
    }

    pub fn ledger(&self, version: Version) -> Result<StateValues> {
        LedgerMap::load(&self.core, version)
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn write_state(&mut self, values: &StateValues) {
        LedgerMap::record(&mut self.core, values).expect("a storable state");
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

#[cfg(test)]
mod tests;

impl ColumnReader for World {
    fn columns(&self, columns: &[ColumnIndex], rows: Range<usize>) -> Result<Vec<Vec<u64>>> {
        self.read_columns(columns, rows)
    }

    fn portfolios(&self) -> Result<Vec<u32>> {
        portfolios::history(&self.core, Version::Live)
    }
}
