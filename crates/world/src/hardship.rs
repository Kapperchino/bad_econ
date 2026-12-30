use crate::policy::POLICY_SCALE;
use crate::tables::{PurseRow, PurseView, Trial, purse};
use bad_econ_compute::storage::words::{narrowed, native, quotient, ratio};
use bad_econ_core::table::{At, Reads};
use bad_econ_domain::demography::LONGEST_EXPOSURE;
use cubecl::prelude::*;

pub const HUNGER: u32 = 0;
pub const COLD: u32 = 1;
const FINENESS: u64 = 4;
const PERSISTENCE: (u32, u32) = (7, 4);

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Ordeal {
    pub people: u32,
    pub(crate) days: u64,
    pub(crate) squares: u64,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Strain {
    pub affected: u32,
    pub rise: u32,
    pub relief: u32,
}

#[cube]
impl Strain {
    pub fn shortage(living: u32, need: u32, received: u32, recovery: u32) -> Strain {
        let units = need - min(need, received);
        let people = min(units, living);
        let unmet = select(people > 0, min(max(units, living), need), 0);
        let each = quotient(
            u64::cast_from(unmet) * u64::cast_from(POLICY_SCALE),
            u64::cast_from(max(need, 1)),
        );
        Strain {
            affected: people,
            rise: u32::cast_from(each),
            relief: recovery,
        }
    }

    pub fn hunger(&self) -> Strain {
        let relief = self.relief * (POLICY_SCALE - self.rise) / POLICY_SCALE;
        Strain {
            affected: self.affected,
            rise: self.rise - min(self.rise, relief),
            relief: self.relief,
        }
    }
}

#[cube]
fn square(days: u64) -> u64 {
    (days * days) >> comptime!(2 * FINENESS)
}

#[cube]
fn share(amount: u64, part: u32, whole: u32) -> u64 {
    let denominator = max(whole, 1);
    native(ratio(narrowed(amount), min(part, denominator), denominator).value)
}

#[cube]
fn less(amount: u64, taken: u64) -> u64 {
    amount - min(amount, taken)
}

#[cube]
impl Ordeal {
    pub fn none() -> Ordeal {
        Ordeal {
            people: 0u32,
            days: 0u64,
            squares: 0u64,
        }
    }

    pub fn at<A>(purse: &PurseView<A>, trial: u32) -> Ordeal
    where
        A: Reads<purse::sufferers> + Reads<purse::suffered> + Reads<purse::squared> + 'static,
    {
        let at = At::<Trial>::new(trial);
        Ordeal {
            people: purse.sufferers(at),
            days: native(purse.suffered(at)),
            squares: native(purse.squared(at)),
        }
    }

    pub fn settle(&self, purse: &mut PurseRow, trial: u32) {
        let at = At::<Trial>::new(trial);
        let kept = u64::cast_from(self.people > 0 && self.days > 0);
        purse.set_sufferers(at, self.people * u32::cast_from(kept));
        purse.set_suffered(at, narrowed(self.days * kept));
        purse.set_squared(at, narrowed(self.squares * kept));
    }

    pub fn joined(&self, other: &Ordeal) -> Ordeal {
        Ordeal {
            people: self.people + other.people,
            days: self.days + other.days,
            squares: self.squares + other.squares,
        }
    }

    pub fn part(&self, people: u32, of: u32) -> Ordeal {
        let affected = u32::cast_from(share(u64::cast_from(self.people), people, of));
        let mut part = Ordeal::none();
        if affected > 0 {
            part = Ordeal {
                people: affected,
                days: share(self.days, affected, self.people),
                squares: share(self.squares, affected, self.people),
            };
        }
        part
    }

    pub fn without(&self, other: &Ordeal) -> Ordeal {
        Ordeal {
            people: self.people - min(self.people, other.people),
            days: less(self.days, other.days),
            squares: less(self.squares, other.squares),
        }
    }

    pub fn mean(&self, living: u32) -> u32 {
        u32::cast_from(quotient(self.days, u64::cast_from(max(living, 1))))
    }

    pub fn severity(&self) -> u32 {
        let mean = self.mean(self.people);
        let square = quotient(self.squares, u64::cast_from(max(self.people, 1)));
        let rms =
            u32::cast_from(f32::cast_from(square).sqrt() * comptime!((1u64 << FINENESS) as f32));
        select(self.people == 1, mean, max(mean, rms))
    }

    fn unevenness(&self) -> f32 {
        let mean = f32::cast_from(self.days) / max(f32::cast_from(self.people), 1.0f32);
        let square = f32::cast_from(self.squares) * comptime!((1u64 << (2 * FINENESS)) as f32)
            / max(f32::cast_from(self.people), 1.0f32);
        clamp(square / max(mean * mean, 1.0f32) - 1.0f32, 0.0f32, 1.0f32)
    }

    fn worsened(&self, rise: u32) -> Ordeal {
        let people = u64::cast_from(self.people);
        let rise = u64::cast_from(rise);
        let increase = rise * (2 * self.days + people * rise);
        Ordeal {
            people: self.people,
            days: self.days + people * rise,
            squares: self.squares + (increase >> comptime!(2 * FINENESS)),
        }
    }

    fn eased(&self, relief: u32) -> Ordeal {
        let healed = self.days <= u64::cast_from(self.people) * u64::cast_from(relief);
        let people = max(f32::cast_from(self.people), 1.0f32);
        let mean = f32::cast_from(self.days) / people;
        let relief = f32::cast_from(relief);
        let leaving = people * self.unevenness() * relief / (mean + relief);
        let staying = people - leaving;
        let days = f32::cast_from(self.days) - leaving * relief / 2.0f32;
        let scale = comptime!((1u64 << (2 * FINENESS)) as f32);
        let squares = f32::cast_from(self.squares) - leaving * relief * relief / 3.0f32 / scale;
        let left = days - staying * relief;
        let squared = squares - (2.0f32 * relief * days - staying * relief * relief) / scale;
        Ordeal {
            people: select(healed, 0, u32::cast_from(max(staying, 0.0f32) + 0.5f32)),
            days: select(healed, 0u64, u64::cast_from(max(left, 0.0f32))),
            squares: select(healed, 0u64, u64::cast_from(max(squared, 0.0f32))),
        }
    }

    fn repeated(&self, affected: u32, living: u32, draw: u32) -> u32 {
        let unit = comptime!(1u64 << u32::BITS);
        let count = u64::cast_from(affected);
        let rate = quotient(count * unit, u64::cast_from(max(living, 1)));
        let persistent = min(
            unit,
            rate * comptime!(PERSISTENCE.0 as u64) / comptime!(PERSISTENCE.1 as u64),
        );
        let expected = max(rate * u64::cast_from(self.people), persistent * count);
        let overlap = (expected + u64::cast_from(draw)) >> comptime!(u32::BITS as u64);
        let fewest = affected - min(affected, living - min(self.people, living));
        clamp(u32::cast_from(overlap), fewest, min(affected, self.people))
    }

    pub fn endured(&self, strain: &Strain, living: u32, draw: u32) -> Ordeal {
        let worse = select(strain.rise > 0, min(strain.affected, living), 0);
        let again = self.repeated(worse, living, draw);
        let same = self.part(again, self.people);
        let resting = self.without(&same);
        let fresh = Ordeal {
            people: worse - again,
            days: 0u64,
            squares: 0u64,
        };
        same.worsened(strain.rise)
            .joined(&fresh.worsened(strain.rise))
            .joined(&resting.eased(strain.relief))
            .bearable(living)
    }

    fn bearable(&self, living: u32) -> Ordeal {
        let people = min(self.people, living);
        let longest = comptime!(LONGEST_EXPOSURE as u64);
        Ordeal {
            people,
            days: min(self.days, u64::cast_from(people) * longest),
            squares: min(self.squares, u64::cast_from(people) * square(longest)),
        }
    }

    pub fn bury(&self, dead: u32) -> Ordeal {
        let dead = min(dead, self.people);
        let mut worst = 0u64;
        if dead > 0 {
            let days = max(self.days, 1u64);
            let whole = quotient(self.squares, days);
            let rest = self.squares - whole * days;
            worst = (whole << comptime!(2 * FINENESS))
                + quotient(rest << comptime!(2 * FINENESS), days);
        }
        let gone = u64::cast_from(dead);
        Ordeal {
            people: self.people - dead,
            days: less(self.days, gone * worst),
            squares: less(self.squares, gone * square(worst)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_core::{system, table, testing::run_cases};

    const LIVING: u32 = 1_000;

    #[table]
    pub struct Famine {
        living: u32,
        need: u32,
        served: u32,
        affected: u32,
        hungry_days: u32,
        fed_days: u32,
        people: u32,
        severity: u32,
    }

    #[system(over = Famine)]
    fn live_through(mut famine: FamineRow) {
        let mut ordeal = Ordeal::none();
        for day in 0..famine.hungry_days() + famine.fed_days() {
            let affected = select(day < famine.hungry_days(), famine.affected(), 0);
            let strain = Strain {
                affected,
                rise: 1_000u32,
                relief: 1_000u32,
            };
            ordeal = ordeal.endured(
                &strain,
                famine.living(),
                bad_econ_compute::gpu::random::mix(day),
            );
        }
        famine.set_people(ordeal.people);
        famine.set_severity(ordeal.severity());
    }

    #[system(over = Famine)]
    fn second_day(mut famine: FamineRow) {
        let strain = Strain::shortage(2, 2, 1, 1_000);
        let first = Ordeal::none().endured(&strain, 2, 0);
        let second = first.endured(&strain, 2, famine.affected());
        famine.set_people(second.people);
        famine.set_severity(second.severity());
    }

    #[test]
    fn a_shortage_can_reach_the_same_person_twice_in_a_pair_on_gpu() -> Result<()> {
        let famines = run_cases::<Famine, _>(
            &device(64)?,
            (0u32..8).map(|i| i << 29),
            |famines, row, draw| famines.set_affected(row, draw),
            second_day,
        )?;
        assert!((0..8).all(|row| famines.people(row) == 1));
        assert!((0..8).all(|row| matches!(famines.severity(row), 1_000 | 2_000)));
        assert_eq!(
            (0..8).filter(|&row| famines.severity(row) > 1_500).count(),
            7
        );
        Ok(())
    }

    #[test]
    fn uniform_hardship_keeps_exact_days_through_recovery_on_gpu() -> Result<()> {
        let days = [(1, 1, 0), (1, 5, 2), (1, 5, 5), (LIVING, 5, 2)];
        let famines = run_cases::<Famine, _>(
            &device(64)?,
            days,
            |famines, row, (living, hungry, fed)| {
                famines.set_living(row, living);
                famines.set_affected(row, living);
                famines.set_hungry_days(row, hungry);
                famines.set_fed_days(row, fed);
            },
            live_through,
        )?;
        for (row, (living, hungry, fed)) in days.into_iter().enumerate() {
            assert_eq!(famines.people(row), living * u32::from(hungry > fed));
            assert_eq!(famines.severity(row), (hungry - fed) * 1_000);
        }
        Ok(())
    }

    #[system(over = Famine)]
    fn shortage(mut famine: FamineRow) {
        let strain = Strain::shortage(famine.living(), famine.need(), famine.served(), 0);
        famine.set_people(strain.affected);
        famine.set_severity(strain.rise);
    }

    #[test]
    fn exposure_per_person_handles_large_shortages_on_gpu() -> Result<()> {
        let cases = [
            (0, 0, 0, 0, 0),
            (1_000_000_000, 2_000_000_000, 2_000_000_000, 0, 0),
            (
                1_000_000_000,
                2_000_000_000,
                1_500_000_000,
                500_000_000,
                500,
            ),
            (
                1_000_000_000,
                2_000_000_000,
                500_000_000,
                1_000_000_000,
                750,
            ),
            (u32::MAX, u32::MAX, 0, u32::MAX, 1_000),
        ];
        let famines = run_cases::<Famine, _>(
            &device(64)?,
            cases,
            |famines, row, (living, need, served, _, _)| {
                famines.set_living(row, living);
                famines.set_need(row, need);
                famines.set_served(row, served);
            },
            shortage,
        )?;
        for (row, (_, _, _, affected, rise)) in cases.into_iter().enumerate() {
            assert_eq!(famines.people(row), affected);
            assert_eq!(famines.severity(row), rise);
        }
        Ok(())
    }

    #[system(over = Famine)]
    fn survive_famine(mut famine: FamineRow) {
        let people = famine.living();
        let ordeal = Ordeal {
            people,
            days: 300_000u64 * u64::cast_from(people),
            squares: square(300_000) * u64::cast_from(people),
        };
        let survivors = ordeal.bury(people / 2);
        famine.set_people(survivors.people);
        famine.set_severity(survivors.severity());
    }

    #[test]
    fn removing_deaths_preserves_exposure_in_large_groups_on_gpu() -> Result<()> {
        let groups = [2, 1_000_000_000, u32::MAX];
        let famines = run_cases::<Famine, _>(
            &device(64)?,
            groups,
            |famines, row, people| famines.set_living(row, people),
            survive_famine,
        )?;
        for (row, people) in groups.into_iter().enumerate() {
            assert_eq!(famines.people(row), people.div_ceil(2));
            assert_eq!(famines.severity(row), 300_000);
        }
        Ok(())
    }

    fn chances_of_days_owed(days: u32) -> Vec<f64> {
        (0..days).fold(vec![1.0], |held, _| {
            let at = |owed: usize| held.get(owed).copied().unwrap_or(0.0);
            (0..=held.len())
                .map(|owed| (at(owed.saturating_sub(1)) + at(owed + 1)) / 2.0)
                .collect()
        })
    }

    #[test]
    fn the_hungry_are_counted_apart_from_those_who_eat_on_gpu() -> Result<()> {
        let cases = [
            (0, 60, 0),
            (LIVING, 40, 0),
            (500, 40, 0),
            (LIVING, 10, 10),
            (LIVING, 500, 0),
        ];
        let famines = run_cases::<Famine, _>(
            &device(64)?,
            cases,
            |famines, row, (affected, hungry_days, fed_days)| {
                famines.set_living(row, LIVING);
                famines.set_affected(row, affected);
                famines.set_hungry_days(row, hungry_days);
                famines.set_fed_days(row, fed_days);
            },
            live_through,
        )?;
        let outcome = |row| -> (u32, u32) { (famines.people(row), famines.severity(row)) };
        assert_eq!(outcome(0).0, 0);
        let (everyone, longest) = outcome(1);
        assert_eq!(everyone, LIVING);
        assert!(longest.abs_diff(40_000) < 2_000, "{longest}");
        let (some, hungry) = outcome(2);
        let chances = chances_of_days_owed(40);
        let suffering = 1.0 - chances[0];
        let squares = chances
            .iter()
            .enumerate()
            .map(|(owed, chance)| (owed * owed) as f64 * chance)
            .sum::<f64>();
        let expected = (squares / suffering).sqrt() * 1_000.0;
        let people = suffering * f64::from(LIVING);
        assert!((f64::from(some) / people - 1.0).abs() < 0.1, "{some}");
        assert!((f64::from(hungry) / expected - 1.0).abs() < 0.1, "{hungry}");
        assert_eq!(outcome(3).0, 0);
        let (_, starving) = outcome(4);
        assert!(
            (350_000..=LONGEST_EXPOSURE).contains(&starving),
            "{starving}"
        );
        Ok(())
    }
}
