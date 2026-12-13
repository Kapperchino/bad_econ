use crate::{
    EconomyConfig,
    shape::StoredColumn,
    tables::{
        Actor, Firm, account_column, actor, field_column, firm, history_column, retail_column,
    },
};
use bad_econ_compute::storage::{
    tiles::Words,
    words::{Ticks, read_ticks, store},
};
use bad_econ_core::{
    system::{touch_read, touch_write},
    table::{ColumnId, ColumnMarker, Table, TableName},
};
use bad_econ_domain::{
    BASE_FIELDS, CommercialAccount, Field, Good, GoodAccount, RetailAccount, RetailHistory,
};
use cubecl::prelude::*;
use std::cmp::Ordering;

const MEMBERS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnSet {
    Named([Option<ColumnId>; MEMBERS]),
    Every,
}

impl ColumnSet {
    pub fn new(columns: &[ColumnId]) -> Self {
        assert!(
            columns.len() <= MEMBERS,
            "a ledger field names at most {MEMBERS} columns"
        );
        Self::Named(std::array::from_fn(|at| columns.get(at).copied()))
    }

    fn family(field: Field) -> Self {
        let family: &[Field] = match field {
            Field::FirstInput => &[Field::FirstInput, Field::SecondInput],
            Field::FirstInputCost => &[Field::FirstInputCost, Field::SecondInputCost],
            Field::BasicFirstInput => &[Field::BasicFirstInput, Field::BasicSecondInput],
            Field::LaborMinutes => &[
                Field::LaborMinutes,
                Field::InputTicks,
                Field::OutputTicks,
                Field::FirstInput,
                Field::SecondInput,
            ],
            Field::BasicLaborMinutes => &[
                Field::BasicLaborMinutes,
                Field::BasicInputTicks,
                Field::BasicOutputTicks,
                Field::BasicFirstInput,
                Field::BasicSecondInput,
            ],
            Field::Infants => &[
                Field::Infants,
                Field::Children,
                Field::YoungAdults,
                Field::OlderAdults,
                Field::Seniors,
            ],
            Field::FemaleInfants => &[
                Field::FemaleInfants,
                Field::FemaleChildren,
                Field::FemaleYoungAdults,
                Field::FemaleOlderAdults,
                Field::FemaleSeniors,
            ],
            Field::CohortBirths => &[
                Field::CohortBirths,
                Field::BackgroundDeaths,
                Field::OccupationalDeaths,
                Field::FamineDeaths,
                Field::ColdDeaths,
                Field::CohortFamineExposure,
                Field::CohortColdExposure,
            ],
            Field::BackgroundDeaths => &[
                Field::BackgroundDeaths,
                Field::OccupationalDeaths,
                Field::FamineDeaths,
                Field::ColdDeaths,
            ],
            _ => std::slice::from_ref(&field),
        };
        Self::new(
            &family
                .iter()
                .map(|&field| field_column(field))
                .collect::<Vec<_>>(),
        )
    }

    fn columns(self) -> Vec<ColumnId> {
        match self {
            Self::Named(columns) => columns.into_iter().flatten().collect(),
            Self::Every => [Actor::schema(), Firm::schema()]
                .iter()
                .flat_map(|schema| &schema.columns)
                .map(|column| column.id)
                .collect(),
        }
    }

    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Named(_), Self::Named(_)) => {
                let held = self.columns();
                let added = other
                    .columns()
                    .into_iter()
                    .filter(|column| !held.contains(column));
                Self::new(&held.iter().copied().chain(added).collect::<Vec<_>>())
            }
            _ => Self::Every,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Holders {
    Everyone,
    Firms,
    Mixed,
}

impl Holders {
    fn union(self, other: Self) -> Self {
        match self == other {
            true => self,
            false => Self::Mixed,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct LedgerField {
    stored: StoredColumn,
    #[cube(comptime)]
    columns: ColumnSet,
    #[cube(comptime)]
    holders: Holders,
}

#[cube]
impl LedgerField {
    fn everyone(config: &EconomyConfig, index: u32, #[comptime] columns: ColumnSet) -> Self {
        LedgerField {
            stored: config.shape().actors(index),
            columns,
            holders: Holders::Everyone,
        }
    }

    fn firms(stored: StoredColumn, #[comptime] columns: ColumnSet) -> Self {
        LedgerField {
            stored,
            columns,
            holders: Holders::Firms,
        }
    }

    pub fn of(config: &EconomyConfig, #[comptime] field: Field) -> Self {
        Self::everyone(
            config,
            comptime!(field as u32).runtime(),
            comptime!(ColumnSet::new(&[field_column(field)])),
        )
    }

    pub fn member(config: &EconomyConfig, #[comptime] first: Field, offset: u32) -> Self {
        Self::everyone(
            config,
            comptime!(first as u32) + offset,
            comptime!(ColumnSet::family(first)),
        )
    }

    pub fn good(config: &EconomyConfig, #[comptime] account: GoodAccount, good: u32) -> Self {
        Self::indexed_good(config, account, good - 1)
    }

    pub fn indexed_good(
        config: &EconomyConfig,
        #[comptime] account: GoodAccount,
        index: u32,
    ) -> Self {
        Self::everyone(
            config,
            comptime!(account.first_column() as u32) + index,
            comptime!(ColumnSet::new(&[account_column(account)])),
        )
    }

    pub fn retail(config: &EconomyConfig, good: u32, #[comptime] account: RetailAccount) -> Self {
        let columns = comptime!(ColumnSet::new(&[retail_column(account)]));
        let goods = comptime!(Good::COUNT as u32);
        match comptime!((account as u32).cmp(&(RetailAccount::SoldFinal as u32))) {
            Ordering::Equal => Self::everyone(config, config.firm_tail + good - 1, columns),
            Ordering::Less => Self::firms(
                config
                    .shape()
                    .firms(config.brokerages() + comptime!(account as u32) * goods + good - 1),
                columns,
            ),
            Ordering::Greater => Self::firms(
                config
                    .shape()
                    .firms(config.brokerages() + comptime!(account as u32 - 1) * goods + good - 1),
                columns,
            ),
        }
    }

    pub fn history(config: &EconomyConfig, #[comptime] history: RetailHistory) -> Self {
        Self::firms(
            config.shape().firms(
                config.fields
                    - config.firm_tail
                    - comptime!((Good::COUNT + history.offset()) as u32),
            ),
            comptime!(ColumnSet::new(&[history_column(history)])),
        )
    }

    pub fn commercial(config: &EconomyConfig, #[comptime] account: CommercialAccount) -> Self {
        Self::firms(
            config.shape().firms(comptime!(account as u32).runtime()),
            comptime!(ColumnSet::new(&[firm::brokerage::ID])),
        )
    }

    pub fn shipment(config: &EconomyConfig, good_index: u32, slot: u32) -> Self {
        Self::everyone(
            config,
            comptime!(BASE_FIELDS as u32) + good_index * config.ring + slot,
            comptime!(ColumnSet::new(&[actor::shipments::ID])),
        )
    }

    pub fn awaiting(config: &EconomyConfig, good_index: u32, slot: u32) -> Self {
        Self::everyone(
            config,
            comptime!(BASE_FIELDS as u32)
                + (good_index + comptime!(Good::COUNT as u32)) * config.ring
                + slot,
            comptime!(ColumnSet::new(&[actor::awaiting_cartage::ID])),
        )
    }

    pub fn rail(config: &EconomyConfig, field: u32) -> Self {
        Self::everyone(
            config,
            field,
            comptime!(ColumnSet::new(&[actor::rail_ledger::ID])),
        )
    }

    pub fn indexed(config: &EconomyConfig, index: u32, #[comptime] column: ColumnId) -> Self {
        let columns = comptime!(ColumnSet::new(&[column]));
        if comptime!(column.table == Firm::NAME) {
            Self::firms(config.shape().firms(index), columns)
        } else {
            Self::everyone(config, index, columns)
        }
    }

    pub fn any(config: &EconomyConfig, field: u32) -> Self {
        LedgerField {
            stored: config.shape().logical(field),
            columns: ColumnSet::Every,
            holders: Holders::Mixed,
        }
    }

    pub fn either(first: bool, one: LedgerField, other: LedgerField) -> Self {
        LedgerField {
            stored: StoredColumn {
                origin: select(first, one.stored.origin, other.stored.origin),
                first: select(first, one.stored.first, other.stored.first),
            },
            columns: comptime!(one.columns.union(other.columns)),
            holders: comptime!(one.holders.union(other.holders)),
        }
    }

    pub fn cell(&self, actor: u32) -> u32 {
        self.stored.cell(actor)
    }

    pub fn load(&self, words: &Words, actor: u32) -> Ticks {
        comptime!(self.columns.columns().into_iter().for_each(touch_read));
        match comptime!(self.holders) {
            Holders::Everyone => read_ticks(words, self.stored.cell(actor)),
            Holders::Firms | Holders::Mixed => self.stored.load(words, actor),
        }
    }

    pub fn store(&self, words: &mut Words, actor: u32, amount: Ticks) {
        comptime!(self.columns.columns().into_iter().for_each(touch_write));
        match comptime!(self.holders) {
            Holders::Everyone => store(words, self.stored.cell(actor), amount),
            Holders::Firms | Holders::Mixed => self.stored.store(words, actor, amount),
        }
    }

    pub fn posted(&self, actor: u32) -> u32 {
        comptime!(assert!(
            self.holders == Holders::Everyone,
            "event legs post only to columns every actor holds"
        ));
        comptime!(self.columns.columns().into_iter().for_each(touch_write));
        self.stored.cell(actor)
    }
}
