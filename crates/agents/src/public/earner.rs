use crate::*;
use bad_econ_domain::{labor::UnionStanding, legislation::SETTING_SCALE};

const NO_WORKER: u32 = u32::MAX;

#[cube]
pub fn income_tax(ledger: &Ledger<'_>, control: &mut [u32], earnings: Ticks) -> Ticks {
    ratio(
        earnings,
        ledger.config.statutes.setting(Statute::IncomeTax),
        SETTING_SCALE,
    )
    .record(control)
}

#[derive(CubeType)]
pub struct Earner {
    pub household: u32,
}

#[cube]
impl Earner {
    pub fn private_wages(&self, ledger: &Ledger<'_>) -> Ticks {
        positive(
            ledger.value(Field::GrossIncome, self.household),
            ledger.value(Field::OpeningGrossIncome, self.household),
        )
    }

    pub fn workers(&self, ledger: &Ledger<'_>) -> u32 {
        match comptime!(ledger.config.household_members) {
            HouseholdMembers::Multiple => ledger.number(Field::EligibleWorkers, self.household),
            HouseholdMembers::Single => u32::cast_from(
                ledger.number(Field::Worker, self.household) != NO_WORKER
                    && ledger.number(Field::MedicalOfficers, self.household) == 0,
            ),
        }
    }

    fn proprietors(&self, ledger: &Ledger<'_>) -> u32 {
        let investment = ledger.number(Field::InvestmentFirm, self.household);
        u32::cast_from(
            investment > 0
                && ledger
                    .code::<EnterpriseState>(assigned_row(investment))
                    .before(EnterpriseState::Closed),
        )
    }

    fn landless(&self, ledger: &Ledger<'_>) -> bool {
        ledger.number(Field::LandPlots, self.household) == 0
    }

    pub fn idle(&self, ledger: &Ledger<'_>) -> u32 {
        let workers = self.workers(ledger);
        let occupied = self.proprietors(ledger) + ledger.number(Field::Employed, self.household);
        select(self.landless(ledger), workers - min(workers, occupied), 0)
    }

    pub fn striking(&self, ledger: &Ledger<'_>) -> bool {
        match comptime!(ledger.config.labor) {
            LaborOrganization::Individual => false,
            LaborOrganization::Unions => ledger
                .code::<UnionStanding>(self.household)
                .is(UnionStanding::Striking),
        }
    }

    pub fn unemployed(&self, ledger: &Ledger<'_>) -> u32 {
        select(self.striking(ledger), 0, self.idle(ledger))
    }

    pub fn applicants(&self, ledger: &Ledger<'_>, rate: u32) -> u32 {
        let household = self.household;
        let workers = self.workers(ledger);
        let offered = times32(ledger.number(Field::Hours, household), rate);
        let tempted = select(
            lt(offered, self.private_wages(ledger)),
            0,
            ledger.number(Field::Employed, household),
        );
        let settled = self.landless(ledger) && ledger.number(Field::MoveDue, household) == 0;
        select(
            settled,
            min(
                self.idle(ledger) + tempted,
                workers - min(workers, self.proprietors(ledger)),
            ),
            0,
        )
    }
}
