use super::{
    earner::{Earner, income_tax},
    medicine::{care_needed, practice_day},
    treasury::rateable,
};
use crate::{households::daily_capacity, *};
use bad_econ_core::{
    system,
    system::RowId,
    tally::{Columns, Fill, Sheet},
};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{
    host::{Books, Control},
    legislation::wage_floor,
    policy::MAXIMUM_WAGE,
    tables::Actor,
};

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Return {
        Patients = 0,
        Duty = 1,
        Wages = 2,
        Hours = 3,
        Receipts = 4,
        Funds = 5,
        Means = 6,
        Claims = 7,
    }
}

pub struct Parish;

impl Sheet for Parish {
    const COLUMNS: usize = Return::ALL.len();
}

#[system(over = Actor)]
pub fn survey_parish(id: RowId, books: Books, mut control: Control, mut returns: Fill<Parish>) {
    let row = id.row;
    let config = &books.config;
    let ledger = Ledger::new(&books.words, config);
    let control = &mut control.words;
    let wages = Earner { household: row }.private_wages(&ledger);
    let capacity = daily_capacity(config, ledger.number(Field::Fatigue, row));
    let duty = times32(
        ledger.number(Field::MedicalOfficers, row),
        practice_day(config, capacity),
    );
    let means = rateable(&ledger, control, row);
    returns.fill(column(Return::Patients), care_needed(&ledger, control, row));
    returns.fill(column(Return::Duty), duty);
    returns.fill(column(Return::Wages), wages);
    returns.fill(column(Return::Hours), ledger.value(Field::Hours, row));
    returns.fill(
        column(Return::Receipts),
        income_tax(&ledger, control, wages),
    );
    returns.fill(column(Return::Funds), ledger.value(Field::PublicFunds, row));
    returns.fill(
        column(Return::Means),
        select(
            books.profiles.at(Ref::new(row)).kind().is_household(),
            zero(),
            means,
        ),
    );
    returns.fill(
        column(Return::Claims),
        ledger.value(Field::PublicClaims, row),
    );
}

#[cube]
fn column(#[comptime] entry: Return) -> u32 {
    u32::new(comptime!(i64::from(entry as u32)))
}

#[derive(CubeType)]
pub struct Census {
    returns: Columns<Parish>,
}

#[cube]
impl Census {
    pub fn of(returns: Columns<Parish>) -> Census {
        Census { returns }
    }

    pub fn total(&self, #[comptime] entry: Return) -> Ticks {
        self.returns.total(column(entry))
    }

    pub fn going_wage(&self, config: &EconomyConfig) -> u32 {
        let hours = native(self.total(Return::Hours));
        let paid = min(
            native(self.total(Return::Wages)).div_ceil(max(hours, 1)),
            comptime!(MAXIMUM_WAGE as u64),
        );
        max(
            select(hours == 0, config.starting_wage, u32::cast_from(paid)),
            wage_floor(config),
        )
    }
}
