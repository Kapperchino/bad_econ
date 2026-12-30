use super::{Fortune, HOUSEHOLD_CASH, Wallets, cohorts};
use crate::tables::{Band, PurseView};
use bad_econ_compute::{
    gpu::random::mix,
    storage::{
        layout::LOW_WORD,
        words::{Ticks, narrowed, native, plus, positive, quotient_up, times, zero},
    },
};
use bad_econ_core::{groups::Spread, table::At};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Relief {
    pub target: Ticks,
    pub stock: Ticks,
    pub price: Ticks,
    pub heating: Ticks,
}

#[cube]
impl Relief {
    pub fn settle(&self, wallets: &Wallets, fortune: &Fortune, control: &mut [u32]) -> Ticks {
        let food = positive(self.target, self.stock);
        let cost = times(food, self.price.extract(LOW_WORD)).record(control);
        let bill = plus(cost, self.heating).record(control);
        #[comptime]
        match &wallets.purses {
            ComptimeOption::None => fortune.missing(bill, self.price),
            ComptimeOption::Some(purses) =>
            {
                #[comptime]
                match &fortune.spread {
                    ComptimeOption::None => fortune.missing(bill, self.price),
                    ComptimeOption::Some(cash) => {
                        let mut purse = Wallets::claim(purses, fortune.household);
                        cohorts::store_aligned(&mut purse, cash);
                        let missing = self.by_band(&purse.view(), fortune, cash, control);
                        if fortune.people > 1 {
                            missing
                        } else {
                            fortune.missing(bill, self.price)
                        }
                    }
                }
            }
        }
    }

    fn by_band(
        &self,
        purse: &PurseView,
        fortune: &Fortune,
        cash: &Spread,
        control: &mut [u32],
    ) -> Ticks {
        let mut held = 0u64;
        for rank in 0..cash.bands() {
            let bread = native(purse.bread(At::<Band>::new(rank)));
            held += select(cash.band(rank).members > 0, bread, 0u64);
        }
        let incoming = native(self.stock) - min(held, native(self.stock));
        let mut missing = zero();
        for rank in 0..cash.bands() {
            let band = cash.band(rank);
            let wanted = cohorts::portion(native(self.target), band.members, fortune.people);
            let arriving = cohorts::portion(incoming, band.members, fortune.people);
            let owned = native(purse.bread(At::<Band>::new(rank)));
            let bread = wanted - min(wanted, owned + arriving);
            let fuel = cohorts::portion(native(self.heating), band.members, fortune.people);
            let cost = times(narrowed(bread), self.price.extract(LOW_WORD)).record(control);
            let each = quotient_up(
                native(plus(cost, narrowed(fuel)).record(control)),
                u64::cast_from(max(band.members, 1)),
            );
            let poor = band
                .part(
                    each,
                    mix(fortune.lot + rank),
                    comptime!(HOUSEHOLD_CASH.shape),
                )
                .poorer;
            let due = each * u64::cast_from(poor.members);
            missing = plus(missing, narrowed(due - min(poor.amount, due))).record(control);
        }
        missing
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        configuration::Configured,
        host::Control,
        tables::{Actor, ActorRow, Purse},
        world::{Opening, World},
    };
    use anyhow::Result;
    use bad_econ_compute::{storage::words::ticks, testing::device};
    use bad_econ_core::{system, world::Version};
    use bad_econ_domain::{
        BAND_WORDS, CASH_WORDS, Detail, Economy, Experiment, Field, GroupTarget, PURSE_WORDS,
        Scenario,
    };

    #[system(over = Actor)]
    fn claim_bread(mut row: ActorRow, wallets: Wallets, mut control: Control) {
        if row.id().row() < 6 {
            let fortune = wallets.open(&row.view());
            let claim = Relief {
                target: ticks(8, 0),
                stock: ticks(4, 0),
                price: ticks(10, 0),
                heating: zero(),
            }
            .settle(&wallets, &fortune, &mut control.words);
            row.set_public_claims(claim);
        }
    }

    #[test]
    fn relief_uses_the_bread_of_each_occupied_band_after_settlement_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        for row in 0..6 {
            let broke = [2, 2, 0, 1, 0, 2][row];
            let savers = [2, 2, 4, 0, 0, 2][row];
            let cash = [200, 200, 4, 0, 0, 1u64 << 35][row];
            state.set(Field::LivingMembers, row, u64::from(broke + savers));
            state.set(Field::Cash, row, cash);
            let purse = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            purse.fill(0);
            let height = [10, 10, 1, 0, 0, 65535][row] << 16;
            purse[..5].copy_from_slice(&[broke, savers, cash as u32, (cash >> 32) as u32, height]);
            purse[CASH_WORDS] = [2, 0, 0, 1, 0, 2][row];
            purse[CASH_WORDS + 2] = [0, 0, 99, 0, 0, 0][row];
            purse[CASH_WORDS + BAND_WORDS] = [2, 4, 4, 0, 0, 2][row];
            purse[CASH_WORDS + BAND_WORDS + 2] = [4, 4, 0, 0, 0, 4][row];
        }
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        };
        let world = World::new(&device, opening)?;
        world.play().run(claim_bread);
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        assert_eq!(
            [0, 1, 2, 3, 4, 5].map(|row| state.get(Field::PublicClaims, row)),
            [40, 20, 36, 40, 0, 40]
        );
        let settled = world.read::<Purse>()?;
        assert_eq!([0, 1].map(|band| settled.bread(1, band)), [2, 2]);
        assert_eq!(settled.bread(2, 0), 99);
        assert_eq!(settled.amount(5, 0), 1u64 << 35);
        Ok(())
    }
}
