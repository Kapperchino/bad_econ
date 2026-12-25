use anyhow::Result;
use bad_econ_domain::{ActorRows, Position, property::PropertyConfig};
use std::ops::ControlFlow;

#[derive(Clone, Copy)]
struct Household {
    position: Position,
    row: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    distance: u32,
    row: usize,
}

const SCANNED_ESTATES: usize = 32;

pub enum Neighbors<'a> {
    Scanned(&'a ActorRows),
    Indexed(HouseholdIndex),
}

impl<'a> Neighbors<'a> {
    pub fn of(actors: &'a ActorRows, estates: usize) -> Self {
        match estates {
            0..=SCANNED_ESTATES => Self::Scanned(actors),
            _ => Self::Indexed(HouseholdIndex::new(actors)),
        }
    }

    fn closest(&self, origin: Position, admits: impl Fn(&Household) -> bool) -> Option<usize> {
        match self {
            Self::Scanned(actors) => actors.nearest(origin, |row| {
                actors.kind(row).is_household()
                    && admits(&Household {
                        position: actors.position(row),
                        row,
                    })
            }),
            Self::Indexed(households) => households
                .closest(origin, admits)
                .map(|candidate| candidate.row),
        }
    }

    pub fn nearest(
        &self,
        property: Option<&PropertyConfig>,
        origin: Position,
        living: impl Fn(usize) -> bool,
    ) -> Result<Option<usize>> {
        let region = property
            .map(|property| property.region(origin).map(|region| property.at(region)))
            .transpose()?;
        let inside = region.and_then(|region| {
            self.closest(origin, |household| {
                region.contains(household.position) && living(household.row)
            })
        });
        Ok(inside.or_else(|| self.closest(origin, |household| living(household.row))))
    }
}

pub struct HouseholdIndex {
    width: u32,
    ends: Vec<usize>,
    households: Vec<Household>,
}

impl HouseholdIndex {
    fn new(actors: &ActorRows) -> Self {
        let mut households = Vec::with_capacity(actors.len());
        households.extend(
            (0..actors.len())
                .filter(|&row| actors.kind(row).is_household())
                .map(|row| Household {
                    position: actors.position(row),
                    row,
                }),
        );
        let extent = households
            .iter()
            .map(|household| household.position.x.saturating_add(1))
            .max()
            .unwrap_or(1);
        let strips = u32::try_from(households.len().isqrt().max(1)).unwrap_or(u32::MAX);
        let width = extent.div_ceil(strips).max(1);
        let column = |household: &Household| (household.position.x / width) as usize;
        let mut starts = vec![0; extent.div_ceil(width) as usize + 1];
        households
            .iter()
            .for_each(|household| starts[column(household) + 1] += 1);
        starts.iter_mut().fold(0, |past, start| {
            *start += past;
            *start
        });
        let mut placed = households.clone();
        households.into_iter().for_each(|household| {
            let next = &mut starts[column(&household)];
            placed[*next] = household;
            *next += 1;
        });
        starts.pop();
        Self {
            width,
            ends: starts,
            households: placed,
        }
    }

    fn columns(&self) -> usize {
        self.ends.len()
    }

    fn column(&self, column: usize) -> &[Household] {
        let start = match column {
            0 => 0,
            _ => self.ends[column - 1],
        };
        &self.households[start..self.ends[column]]
    }

    fn closest(&self, origin: Position, admits: impl Fn(&Household) -> bool) -> Option<Candidate> {
        let home = ((origin.x / self.width) as usize).min(self.columns() - 1);
        let right = self.sweep(home..self.columns(), origin, &admits, None);
        self.sweep((0..home).rev(), origin, &admits, right)
    }

    fn sweep(
        &self,
        mut columns: impl Iterator<Item = usize>,
        origin: Position,
        admits: &impl Fn(&Household) -> bool,
        best: Option<Candidate>,
    ) -> Option<Candidate> {
        let outcome = columns.try_fold(best, |best, column| match best {
            Some(found) if self.gap(column, origin.x) > found.distance => ControlFlow::Break(best),
            _ => ControlFlow::Continue(
                self.column(column)
                    .iter()
                    .filter(|household| admits(household))
                    .map(|household| Candidate {
                        distance: origin.distance(household.position),
                        row: household.row,
                    })
                    .chain(best)
                    .min(),
            ),
        });
        match outcome {
            ControlFlow::Break(best) | ControlFlow::Continue(best) => best,
        }
    }

    fn gap(&self, column: usize, x: u32) -> u32 {
        let lower = column as u32 * self.width;
        let upper = lower + (self.width - 1);
        lower.saturating_sub(x).max(x.saturating_sub(upper))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_domain::{Experiment, Scenario};

    #[test]
    fn scanned_and_indexed_neighbors_agree() -> Result<()> {
        let scenario = Scenario::industrial(5_000, 42, Experiment::Baseline)?;
        let actors = scenario.initial()?.actors;
        let property = scenario.config().property.as_ref();
        let scanned = Neighbors::of(&actors, SCANNED_ESTATES);
        let indexed = Neighbors::of(&actors, SCANNED_ESTATES + 1);
        for estate in (0..actors.len()).step_by(37) {
            for thinned in [1, 2, 997, usize::MAX] {
                let living = |row: usize| row != estate && row.is_multiple_of(thinned);
                let [scanned, indexed] = [&scanned, &indexed]
                    .map(|neighbors| neighbors.nearest(property, actors.position(estate), living));
                assert_eq!(scanned?, indexed?, "estate {estate} of 1 in {thinned}");
            }
        }
        Ok(())
    }
}
