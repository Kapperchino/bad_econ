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

pub struct LivingHouseholds {
    width: u32,
    columns: Vec<Vec<Household>>,
}

impl LivingHouseholds {
    pub fn new(actors: &ActorRows, living: impl Fn(usize) -> bool) -> Self {
        let households = (0..actors.len())
            .filter(|&row| actors.kind(row).is_household() && living(row))
            .map(|row| Household {
                position: actors.at(row).position,
                row,
            })
            .collect::<Vec<_>>();
        let extent = households
            .iter()
            .map(|household| household.position.x.saturating_add(1))
            .max()
            .unwrap_or(1);
        let strips = u32::try_from(households.len().isqrt().max(1)).unwrap_or(u32::MAX);
        let width = extent.div_ceil(strips).max(1);
        let columns = households.into_iter().fold(
            vec![Vec::new(); extent.div_ceil(width) as usize],
            |mut columns, household| {
                columns[(household.position.x / width) as usize].push(household);
                columns
            },
        );
        Self { width, columns }
    }

    pub fn nearest(
        &self,
        property: Option<&PropertyConfig>,
        origin: Position,
    ) -> Result<Option<usize>> {
        let region = property
            .map(|property| property.region(origin).map(|region| property.at(region)))
            .transpose()?;
        let inside =
            region.and_then(|region| self.closest(origin, |position| region.contains(position)));
        Ok(inside
            .or_else(|| self.closest(origin, |_| true))
            .map(|candidate| candidate.row))
    }

    fn closest(&self, origin: Position, admits: impl Fn(Position) -> bool) -> Option<Candidate> {
        let home = ((origin.x / self.width) as usize).min(self.columns.len() - 1);
        let right = self.sweep(home..self.columns.len(), origin, &admits, None);
        self.sweep((0..home).rev(), origin, &admits, right)
    }

    fn sweep(
        &self,
        mut columns: impl Iterator<Item = usize>,
        origin: Position,
        admits: &impl Fn(Position) -> bool,
        best: Option<Candidate>,
    ) -> Option<Candidate> {
        let outcome = columns.try_fold(best, |best, column| match best {
            Some(found) if self.gap(column, origin.x) > found.distance => ControlFlow::Break(best),
            _ => ControlFlow::Continue(
                self.columns[column]
                    .iter()
                    .filter(|household| admits(household.position))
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
