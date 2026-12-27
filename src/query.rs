use anyhow::{Context, Result};
use bad_econ_domain::{
    ActorKind, Checkpoint, Field, HousingState, Restored, State, labor::UnionStanding,
};
use clap::ValueEnum;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fmt::{self, Display, Formatter},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, ValueEnum)]
pub enum Trait {
    Wealth,
    Job,
    Housing,
    Union,
    Region,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct Class {
    rank: u64,
    name: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Share {
    pub rows: u64,
    pub people: u64,
    pub touched: u64,
    pub total: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Breakdown {
    pub field: Field,
    pub by: Trait,
    pub shares: BTreeMap<String, Share>,
    #[serde(skip)]
    order: Vec<Class>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Answer {
    pub state: String,
    pub day: u64,
    pub breakdowns: Vec<Breakdown>,
}

pub fn field(name: &str) -> Result<Field> {
    Field::ALL
        .into_iter()
        .find(|field| format!("{field:?}").eq_ignore_ascii_case(name))
        .with_context(|| {
            let known = Field::ALL.map(|field| format!("{field:?}"));
            format!("no field is named {name}; there are {}", known.join(", "))
        })
}

impl Trait {
    fn class(self, state: &State, row: usize) -> Result<Class> {
        let value = |field| state.get(field, row);
        Ok(match self {
            Self::Wealth => {
                let each = value(Field::Cash) / value(Field::LivingMembers).max(1);
                match each.checked_ilog10() {
                    None => Class::new(0, "no cash"),
                    Some(tens) => {
                        let least = 10u64.pow(tens);
                        Class::new(least, &format!("{least} or more"))
                    }
                }
            }
            Self::Job => {
                let employer = state.assigned(Field::Job, row).row();
                match employer.map(|firm| state.actors.kind(firm)) {
                    Some(ActorKind::Firm(good)) => {
                        Class::new(good as u64 + 1, &format!("{good:?} firm"))
                    }
                    Some(ActorKind::Household) | None => Class::new(0, "no job"),
                }
            }
            Self::Housing => {
                let housing = state.code::<HousingState>(row)?;
                Class::new(housing as u64, &format!("{housing:?}"))
            }
            Self::Union => {
                let standing = state.code::<UnionStanding>(row)?;
                match (standing, value(Field::UnionMembers)) {
                    (UnionStanding::Working, 0) => Class::new(0, "not in a union"),
                    (UnionStanding::Working, _) => Class::new(1, "has union members"),
                    (standing, _) => Class::new(standing as u64 + 1, &format!("{standing:?}")),
                }
            }
            Self::Region => {
                let region = value(Field::PropertyRegion);
                Class::new(region, &format!("region {region}"))
            }
        })
    }
}

impl Class {
    fn new(rank: u64, name: &str) -> Self {
        Self {
            rank,
            name: name.to_owned(),
        }
    }
}

impl Share {
    fn with(self, people: u64, value: u64) -> Self {
        Self {
            rows: self.rows + 1,
            people: self.people + people,
            touched: self.touched + people * u64::from(value > 0),
            total: self.total + value,
        }
    }

    fn joined(self, other: Self) -> Self {
        Self {
            rows: self.rows + other.rows,
            people: self.people + other.people,
            touched: self.touched + other.touched,
            total: self.total + other.total,
        }
    }

    fn each(self) -> f64 {
        self.total as f64 / self.people.max(1) as f64
    }
}

impl Display for Share {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:>12}{:>12}{:>18}{:>16.2}{:>16}",
            self.rows,
            self.people,
            self.total,
            self.each(),
            self.touched
        )
    }
}

impl Breakdown {
    pub fn of(state: &State, field: Field, by: Trait) -> Result<Self> {
        let shares = (0..state.actors.len())
            .filter(|&row| state.actors.kind(row).is_household())
            .map(|row| (row, state.get(Field::LivingMembers, row)))
            .filter(|&(_, people)| people > 0)
            .try_fold(
                BTreeMap::<Class, Share>::new(),
                |mut shares, (row, people)| -> Result<_> {
                    let share = shares.entry(by.class(state, row)?).or_default();
                    *share = share.with(people, state.get(field, row));
                    Ok(shares)
                },
            )?;
        Ok(Self {
            field,
            by,
            order: shares.keys().cloned().collect(),
            shares: shares
                .into_iter()
                .map(|(class, share)| (class.name, share))
                .collect(),
        })
    }

    pub fn everyone(&self) -> Share {
        self.shares
            .values()
            .copied()
            .fold(Share::default(), Share::joined)
    }
}

impl Display for Breakdown {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let title = format!(
            "{:?} by {}",
            self.field,
            format!("{:?}", self.by).to_lowercase()
        );
        writeln!(
            f,
            "\n{title:<32}{:>12}{:>12}{:>18}{:>16}{:>16}",
            "rows", "people", "total", "each", "in rows with it"
        )?;
        self.order
            .iter()
            .try_for_each(|class| writeln!(f, "{:<32}{}", class.name, self.shares[&class.name]))?;
        writeln!(f, "{:<32}{}", "everyone", self.everyone())
    }
}

impl Answer {
    pub fn of(state: String, saved: Checkpoint, fields: &[Field], by: Trait) -> Result<Self> {
        let Restored { state: held, .. } = saved.restore()?;
        Ok(Self {
            state,
            day: held.day,
            breakdowns: fields
                .iter()
                .map(|&field| Breakdown::of(&held, field, by))
                .collect::<Result<_>>()?,
        })
    }
}

impl Display for Answer {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        writeln!(f, "{} on day {}", self.state, self.day)?;
        self.breakdowns
            .iter()
            .try_for_each(|breakdown| write!(f, "{breakdown}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_domain::{Detail, Economy, Experiment, GroupTarget, Scenario};

    fn opening(groups: GroupTarget) -> Result<State> {
        Scenario::for_people(
            5_000,
            Detail::from(groups),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?
        .initial()
    }

    #[test]
    fn every_breakdown_adds_up_to_everyone() -> Result<()> {
        [GroupTarget::EACH, GroupTarget::at_least_one(200)]
            .into_iter()
            .try_for_each(|groups| {
                let state = opening(groups)?;
                let sum = |field| {
                    (0..state.actors.len())
                        .filter(|&row| state.actors.kind(row).is_household())
                        .map(|row| state.get(field, row))
                        .sum::<u64>()
                };
                Trait::value_variants().iter().try_for_each(|&by| {
                    let everyone = Breakdown::of(&state, Field::Cash, by)?.everyone();
                    assert_eq!(everyone.people, sum(Field::LivingMembers), "{by:?}");
                    assert_eq!(everyone.total, sum(Field::Cash), "{by:?}");
                    Ok(())
                })
            })
    }

    #[test]
    fn classes_hold_the_people_they_name() -> Result<()> {
        let mut state = opening(GroupTarget::EACH)?;
        let row = (0..state.actors.len())
            .find(|&row| state.assigned(Field::Job, row).row().is_none())
            .context("everybody has a job")?;
        state.set_code(row, HousingState::Homeless);
        state.set(Field::RentArrears, row, 70);
        let arrears = Breakdown::of(&state, Field::RentArrears, Trait::Housing)?;
        assert_eq!(
            arrears.shares["Homeless"],
            Share {
                rows: 1,
                people: 1,
                touched: 1,
                total: 70
            }
        );
        let jobs = Breakdown::of(&state, Field::RentArrears, Trait::Job)?;
        assert_eq!(jobs.shares["no job"].total, 70);
        assert!(jobs.shares.keys().any(|name| name == "Bread firm"));
        Ok(())
    }

    #[test]
    fn a_field_is_found_by_name_whatever_the_case() -> Result<()> {
        assert_eq!(field("rentarrears")?, Field::RentArrears);
        assert!(field("rent").is_err());
        Ok(())
    }
}
