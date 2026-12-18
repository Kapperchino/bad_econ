use super::{
    earner::{Earner, income_tax},
    medicine::{care_needed, practice_day},
    treasury::rateable,
};
use crate::{households::daily_capacity, *};
use anyhow::Result;
use bad_econ_compute::parallel::reduction::sum_tick_columns;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    legislation::wage_floor,
    policy::MAXIMUM_WAGE,
    tables::actor,
};
use burn_wgpu::CubeTensor;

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

const RETURNS: usize = Return::ALL.len();

#[derive(CubeType, CubeLaunch)]
struct ReturnSheet {
    entries: Words,
}

#[cube]
impl ReturnSheet {
    fn enter(&mut self, row: u32, #[comptime] entry: Return, amount: Ticks) {
        self.entries.set_amount(
            (row * comptime!(RETURNS as u32) + comptime!(entry as u32))
                * comptime!(TICK_WORDS as u32),
            amount,
        );
    }
}

#[system(threads)]
#[access(reads(
    Actor::cash,
    Actor::fatigue,
    Actor::gross_income,
    Actor::hours,
    Actor::living_members,
    Actor::medical_officers,
    Actor::opening_gross_income,
    Actor::operating_reserve,
    Actor::public_claims,
    Actor::public_funds
))]
fn survey_parish(
    books: Books,
    mut control: Control,
    mut input: Config<ReturnSheet>,
    members: Members,
) {
    let config = &books.config;
    let row = members.item;
    if row < config.actors {
        let ledger = Ledger::new(&books.words, config);
        let control = &mut control.words;
        let sheet = &mut input.value;
        let wages = Earner { household: row }.private_wages(&ledger);
        let capacity = daily_capacity(config, ledger.number(Field::Fatigue, row));
        let duty = times32(
            ledger.number(Field::MedicalOfficers, row),
            practice_day(config, capacity),
        );
        let means = rateable(&ledger, control, row);
        sheet.enter(row, Return::Patients, care_needed(&ledger, control, row));
        sheet.enter(row, Return::Duty, duty);
        sheet.enter(row, Return::Wages, wages);
        sheet.enter(row, Return::Hours, ledger.value(Field::Hours, row));
        sheet.enter(row, Return::Receipts, income_tax(&ledger, control, wages));
        sheet.enter(row, Return::Funds, ledger.value(Field::PublicFunds, row));
        sheet.enter(
            row,
            Return::Means,
            select(row < config.first_firm, zero(), means),
        );
        sheet.enter(row, Return::Claims, ledger.value(Field::PublicClaims, row));
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct Census {
    totals: Words,
}

#[cube]
impl Census {
    pub fn total(&self, #[comptime] entry: Return) -> Ticks {
        self.totals
            .amount(comptime!(entry as u32 * TICK_WORDS as u32))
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

impl Census {
    pub fn take(host: &EconomyHost<'_>) -> Result<CubeTensor> {
        let device = host.device();
        let rows = host.config().actors as usize;
        let entries = device.empty(rows * RETURNS * TICK_WORDS);
        host.dispatch::<_, ReturnSheet>(
            survey_parish,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| ReturnSheetLaunch {
                entries: entries.buffer_arg(),
            },
        );
        sum_tick_columns(device, entries, [rows, RETURNS], host.control())
    }

    pub fn launch(totals: &CubeTensor) -> CensusLaunch {
        CensusLaunch {
            totals: totals.buffer_arg(),
        }
    }
}
