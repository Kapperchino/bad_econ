use super::{
    earner::{income_tax, private_wages},
    medicine::{care_needed, practice_day},
    treasury::rateable,
};
use crate::{households::daily_capacity, *};
use bad_econ_core::{
    system,
    tally::{Columns, Fill, Sheet},
};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{
    host::Control,
    legislation::wage_floor,
    policy::MAXIMUM_WAGE,
    tables::{Actor, ActorRow},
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
#[dataflow]
pub fn survey_parish(
    row: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
    mut returns: Fill<Parish>,
) {
    let resident = row.view();
    let control = &mut control.words;
    let wages = private_wages(&resident);
    let capacity = daily_capacity(&config, resident.fatigue().extract(LOW_WORD));
    let duty = times32(
        resident.medical_officers().extract(LOW_WORD),
        practice_day(&config, capacity),
    );
    let means = rateable(&config, &resident, control);
    returns.fill(
        column(Return::Patients),
        care_needed(&config, &resident, control),
    );
    returns.fill(column(Return::Duty), duty);
    returns.fill(column(Return::Wages), wages);
    returns.fill(column(Return::Hours), resident.hours());
    returns.fill(
        column(Return::Receipts),
        income_tax(&config, wages, control),
    );
    returns.fill(column(Return::Funds), resident.public_funds());
    returns.fill(
        column(Return::Means),
        select(
            profiles.at(Ref::beside(row.id())).kind().is_household(),
            zero(),
            means,
        ),
    );
    returns.fill(column(Return::Claims), resident.public_claims());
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
            quotient_up(native(self.total(Return::Wages)), max(hours, 1)),
            comptime!(MAXIMUM_WAGE as u64),
        );
        max(
            select(hours == 0, config.starting_wage, u32::cast_from(paid)),
            wage_floor(config),
        )
    }
}
