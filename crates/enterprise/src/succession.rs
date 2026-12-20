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

pub struct HouseholdIndex {
    width: u32,
    ends: Vec<usize>,
    households: Vec<Household>,
}

impl HouseholdIndex {
    pub fn new(actors: &ActorRows, rows: impl Iterator<Item = usize>) -> Self {
        let mut households = Vec::with_capacity(actors.len());
        households.extend(
            rows.filter(|&row| actors.kind(row).is_household())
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
        Ok(inside
            .or_else(|| self.closest(origin, |household| living(household.row)))
            .map(|candidate| candidate.row))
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
