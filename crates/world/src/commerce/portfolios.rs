use crate::{
    configuration::EconomyConfig,
    tables::{Contact, Portfolio, contact, portfolio},
};
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_core::{
    table::{ColumnId, ColumnMarker, Mirror, Ref, Table},
    world::{Growth, TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::commerce::*;
use cubecl::prelude::*;

#[cube]
pub fn portfolio_of(config: &EconomyConfig, firm: u32) -> Ref<Portfolio> {
    Ref::<Portfolio>::new(firm - config.first_firm)
}

#[cube]
pub fn contact_of(config: &EconomyConfig, firm: u32, slot: u32) -> Ref<Contact> {
    Ref::<Contact>::new((firm - config.first_firm) * comptime!(PORTFOLIO_SLOTS as u32) + slot)
}

struct SavedColumn {
    column: ColumnId,
    offset: usize,
}

impl SavedColumn {
    const fn of<C: ColumnMarker>(offset: usize) -> Self {
        Self {
            column: C::ID,
            offset,
        }
    }
}

const ACCOUNT_COLUMNS: [SavedColumn; 12] = [
    SavedColumn::of::<portfolio::commission_rate>(COMMISSION_RATE),
    SavedColumn::of::<portfolio::previous_orders>(PREVIOUS_ORDERS),
    SavedColumn::of::<portfolio::settled_orders>(SETTLED_ORDERS),
    SavedColumn::of::<portfolio::repeat_orders>(REPEAT_ORDERS),
    SavedColumn::of::<portfolio::turnover>(TURNOVER),
    SavedColumn::of::<portfolio::referral_expense>(REFERRAL_EXPENSE),
    SavedColumn::of::<portfolio::requested_units>(REQUESTED_UNITS),
    SavedColumn::of::<portfolio::requested_orders>(REQUESTED_ORDERS),
    SavedColumn::of::<portfolio::expected_fees>(EXPECTED_FEES),
    SavedColumn::of::<portfolio::forecast_units>(FORECAST_UNITS),
    SavedColumn::of::<portfolio::forecast_orders>(FORECAST_ORDERS),
    SavedColumn::of::<portfolio::quiet_days>(QUIET_DAYS),
];

const CONTACT_COLUMNS: [SavedColumn; 5] = [
    SavedColumn::of::<contact::key>(0),
    SavedColumn::of::<contact::peer>(1),
    SavedColumn::of::<contact::last_trade>(2),
    SavedColumn::of::<contact::volume>(3),
    SavedColumn::of::<contact::weight>(5),
];

#[derive(Clone, Copy)]
enum SavedTable {
    Accounts,
    Contacts,
}

struct SavedWord {
    cell: usize,
    saved: usize,
}

impl SavedTable {
    fn columns(self) -> &'static [SavedColumn] {
        match self {
            Self::Accounts => &ACCOUNT_COLUMNS,
            Self::Contacts => &CONTACT_COLUMNS,
        }
    }

    fn rows(self, firms: usize) -> usize {
        match self {
            Self::Accounts => firms,
            Self::Contacts => firms * PORTFOLIO_SLOTS,
        }
    }

    fn start(self, row: usize) -> usize {
        match self {
            Self::Accounts => row * PORTFOLIO_WORDS,
            Self::Contacts => {
                row / PORTFOLIO_SLOTS * PORTFOLIO_WORDS
                    + PORTFOLIO_HEADER
                    + row % PORTFOLIO_SLOTS * RELATIONSHIP_WORDS
            }
        }
    }

    fn words(self, mirror: &Mirror, firms: usize) -> impl Iterator<Item = SavedWord> + use<> {
        let stride = mirror.stride;
        let layout = mirror.layout.clone();
        self.columns().iter().flat_map(move |saved| {
            let span = layout.span(saved.column);
            (0..self.rows(firms)).flat_map(move |row| {
                (0..span.words as usize).map(move |word| SavedWord {
                    cell: span.word(stride, row, [0, 0]) + word,
                    saved: self.start(row) + saved.offset + word,
                })
            })
        })
    }

    fn load<T: Table>(self, device: &Device, firms: usize, history: &[u32]) -> TableStore {
        TableStore::written::<T, Mirror>(device, self.rows(firms), |mirror| {
            let saved = history.len() / PORTFOLIO_WORDS;
            self.words(mirror, saved.min(firms))
                .for_each(|word| mirror.words[word.cell] = history[word.saved]);
        })
    }

    fn save(self, mirror: &Mirror, history: &mut [u32]) {
        self.words(mirror, history.len() / PORTFOLIO_WORDS)
            .for_each(|word| history[word.saved] = mirror.words[word.cell]);
    }
}

pub fn accounts(device: &Device, firms: usize, history: &[u32]) -> [TableStore; 2] {
    [
        SavedTable::Accounts.load::<Portfolio>(device, firms, history),
        SavedTable::Contacts.load::<Contact>(device, firms, history),
    ]
}

#[cfg(any(test, feature = "testing"))]
pub fn growth(firms: usize) -> [Growth; 2] {
    let rows = Rows::of(firms);
    [
        Growth::to::<Portfolio>(rows.accounts),
        Growth::to::<Contact>(rows.contacts),
    ]
}

pub struct Rows {
    pub accounts: usize,
    pub contacts: usize,
}

impl Rows {
    pub fn of(firms: usize) -> Self {
        Self {
            accounts: SavedTable::Accounts.rows(firms),
            contacts: SavedTable::Contacts.rows(firms),
        }
    }
}

pub fn history(core: &CoreWorld, version: Version) -> Result<Vec<u32>> {
    let columns = [SavedTable::Accounts, SavedTable::Contacts]
        .into_iter()
        .flat_map(SavedTable::columns)
        .map(|saved| saved.column)
        .collect::<Vec<_>>();
    let mut read = core.read_columns(version, &columns)?;
    let portfolios = Mirror::from(read.table::<Portfolio>());
    let mut history = vec![0; portfolios.rows * PORTFOLIO_WORDS];
    SavedTable::Accounts.save(&portfolios, &mut history);
    SavedTable::Contacts.save(&read.table::<Contact>().into(), &mut history);
    Ok(history)
}
