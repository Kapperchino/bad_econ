use super::{
    Actor, ActorRows, AssignedRow, Field, GroupTarget, Home, Identity, Kinship, PURSE_WORDS,
    Position, Row, Scenario, ScenarioConfig, State, StateValues,
    commerce::{PORTFOLIO_HEADER, PORTFOLIO_WORDS, RELATIONSHIP_WORDS, TURNOVER},
    crews::{self, Homes, Household, Job, Links, Rounds},
    demography::{AGE_FIELDS, FEMALE_FIELDS},
    enterprise::EstateStatus,
    groups::Wealth,
    labor::CHAPTER_WORDS,
    railway::RailCapacityField,
    savings::{Layer, Ordeal, Savings},
};
use anyhow::{Context, Result};
use bad_econ_words::attributes::{Member, Traits, grouped};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};

const NOBODY: u64 = u32::MAX as u64;
const GOOD: usize = 0;
const PEER: usize = 1;

const TIES: [Field; 13] = [
    Field::InvestmentFirm,
    Field::InvestmentGood,
    Field::EquityInvested,
    Field::MedicalOfficers,
    Field::ResearchMinutes,
    Field::PayrollReserve,
    Field::TaxTreasury,
    Field::ChargeTreasury,
    Field::PublicFunds,
    Field::Transit,
    Field::MoveDue,
    Field::SplitPerson,
    Field::ParentHousehold,
];

const FINISHED: [Field; 7] = [
    Field::Employer,
    Field::Employed,
    Field::Hours,
    Field::MoveX,
    Field::MoveY,
    Field::PreviousX,
    Field::PreviousY,
];

pub struct Compressed {
    pub scenario: Scenario,
    pub state: State,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Merging {
    Sum,
    Average,
    Commonest,
    Lowest,
    Highest,
    Remainder(u64),
    Peer,
    Oneself,
    Estate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standing {
    Vacant,
    Shared,
    Whole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    Apart,
    Together,
    Gone,
}

struct Seat {
    actor: Actor,
    standing: Standing,
    sources: Vec<usize>,
}

struct Placed {
    row: usize,
    seat: Seat,
}

struct Resident {
    row: usize,
    placement: Placement,
}

struct Moves(Vec<usize>);

struct Compression<'a> {
    from: &'a Scenario,
    into: &'a Scenario,
    state: &'a State,
}

impl Merging {
    fn of(column: usize) -> Self {
        Field::ALL
            .get(column)
            .map_or(Self::Sum, |field| match field {
                Field::Price
                | Field::PriceQuote
                | Field::FoodPrice
                | Field::GrainQuote
                | Field::Fatigue
                | Field::Grievance
                | Field::EquipmentCondition
                | Field::JobDaysRemaining
                | Field::CohortFamineExposure
                | Field::CohortColdExposure => Self::Average,
                Field::Wage
                | Field::HarvestYear
                | Field::EnterpriseStatus
                | Field::FoodAccess
                | Field::PropertyRegion
                | Field::UnionStanding => Self::Commonest,
                Field::HousingStatus => Self::Lowest,
                Field::CohortDelegate => Self::Highest,
                Field::FoodFraction => Self::Remainder(1000),
                Field::BakingRemainder => Self::Remainder(25),
                Field::Job
                | Field::Employer
                | Field::Landlord
                | Field::Miller
                | Field::BreadShop
                | Field::InvestmentFirm
                | Field::MoveTarget
                | Field::SplitsFrom
                | Field::JoinsGroup => Self::Peer,
                Field::Worker => Self::Oneself,
                Field::EstateSettled => Self::Estate,
                _ => Self::Sum,
            })
    }
}

impl Moves {
    fn of(seats: &[Seat], rows: usize) -> Self {
        Self(
            seats
                .iter()
                .enumerate()
                .flat_map(|(row, seat)| seat.sources.iter().map(move |&source| (source, row)))
                .fold(vec![0; rows], |mut moves, (source, row)| {
                    moves[source] = row;
                    moves
                }),
        )
    }

    fn to(&self, row: usize) -> usize {
        self.0[row]
    }

    fn assigned(&self, word: u64) -> u64 {
        let row = AssignedRow::from(word).row().map(|row| self.to(row));
        AssignedRow::from(row).word()
    }
}

impl Seat {
    fn merged(&self, merging: Merging, held: &[u64], people: &[u64]) -> u64 {
        let values = || self.sources.iter().map(|&row| held[row]);
        match (self.standing, merging) {
            (Standing::Whole, _) => held[self.sources[0]],
            (_, Merging::Sum) => values().sum(),
            (Standing::Vacant, Merging::Oneself) => NOBODY,
            (Standing::Vacant, Merging::Estate) => EstateStatus::Transferred as u64,
            (Standing::Vacant, _) => 0,
            (Standing::Shared, Merging::Estate) => EstateStatus::Open as u64,
            (Standing::Shared, Merging::Lowest | Merging::Oneself) => {
                values().min().unwrap_or_default()
            }
            (Standing::Shared, Merging::Highest) => values().max().unwrap_or_default(),
            (Standing::Shared, Merging::Remainder(whole)) => values().sum::<u64>() % whole,
            (Standing::Shared, Merging::Average) => self.average(held, people),
            (Standing::Shared, Merging::Commonest) => self.commonest(held, people, |_| true),
            (Standing::Shared, Merging::Peer) => self.commonest(held, people, |value| value > 0),
        }
    }

    fn average(&self, held: &[u64], people: &[u64]) -> u64 {
        let members = self
            .sources
            .iter()
            .map(|&row| u128::from(people[row]))
            .sum::<u128>();
        let total = self
            .sources
            .iter()
            .map(|&row| u128::from(held[row]) * u128::from(people[row]))
            .sum::<u128>();
        (total / members.max(1)) as u64
    }

    fn commonest(&self, held: &[u64], people: &[u64], counts: impl Fn(u64) -> bool) -> u64 {
        self.sources
            .iter()
            .filter(|&&row| counts(held[row]))
            .fold(BTreeMap::<u64, u64>::new(), |mut found, &row| {
                *found.entry(held[row]).or_default() += people[row];
                found
            })
            .into_iter()
            .max_by_key(|&(value, members)| (members, Reverse(value)))
            .map_or(0, |(value, _)| value)
    }

    fn savings(&self, state: &State) -> Savings {
        Savings::of(self.sources.iter().filter_map(|&row| {
            let value = |field| state.get(field, row);
            let people = value(Field::LivingMembers) as u32;
            (people > 0).then(|| {
                let mut layer = Layer::holding(people, value(Field::Cash));
                layer.bread = value(Field::Bread);
                layer.coal = value(Field::Coal);
                layer.wood = value(Field::Wood);
                layer.warmed = value(Field::HeatingServed) as u32;
                layer.eaten = value(Field::FoodNeed).saturating_sub(value(Field::Shortage)) as u32;
                layer.income = value(Field::IncomeForecast);
                layer.arrears = value(Field::RentArrears);
                layer.working = match value(Field::Job) {
                    0 => 0,
                    _ => people.min(value(Field::EligibleWorkers) as u32),
                };
                layer.trials = [Field::CohortFamineExposure, Field::CohortColdExposure]
                    .map(|trial| Ordeal::experienced(people, value(trial)));
                layer
            })
        }))
    }
}

impl Compressed {
    pub fn new(scenario: &Scenario, state: &State, people: GroupTarget) -> Result<Self> {
        Self::with_orders(scenario, state, people, GroupTarget::USUAL_ORDERS)
    }

    pub fn with_orders(
        scenario: &Scenario,
        state: &State,
        people: GroupTarget,
        orders: GroupTarget,
    ) -> Result<Self> {
        let config = scenario.config();
        let alone = config.people.is_some()
            && scenario.population_rows() == config.population_size() as usize
            && config.finance.is_none()
            && config.payroll.is_none();
        alone.then_some(()).context(
            "only an ungrouped world of people without finance or payroll can be put into groups",
        )?;
        let into = Scenario::new(ScenarioConfig {
            groups: Some(people),
            order_groups: Some(orders),
            ..config.clone()
        })?;
        let state = Compression {
            from: scenario,
            into: &into,
            state,
        }
        .state()?;
        Ok(Self {
            scenario: into,
            state,
        })
    }
}

impl Compression<'_> {
    fn crews(&self, seats: &[Seat], moves: &Moves) -> Vec<Vec<Job>> {
        let value = |field, row| self.state.get(field, row);
        let map_size = self.into.config().map_size;
        let households = seats
            .iter()
            .map(|seat| Household {
                place: Home {
                    position: seat.actor.position,
                    map_size,
                }
                .district(),
                jobs: seat
                    .sources
                    .iter()
                    .filter(|_| seat.actor.kind.is_household())
                    .map(|&row| Job {
                        employer: match value(Field::Job, row) {
                            0 => 0,
                            job => moves.to(job as usize - 1) as u32 + 1,
                        },
                        workers: value(Field::EligibleWorkers, row) as u32,
                        days: value(Field::JobDaysRemaining, row) as u32,
                        members: value(Field::UnionMembers, row) as u32,
                        standing: value(Field::UnionStanding, row) as u32,
                        grievance: value(Field::Grievance, row) as u32,
                        earnings: value(Field::IncomeForecast, row) as u32,
                        spent: 0,
                    })
                    .filter(|job| job.employer > 0 || job.standing > 0)
                    .collect(),
            })
            .collect::<Vec<_>>();
        crews::seated(&households)
    }

    fn links<const SEATS: usize>(
        &self,
        seat: &Seat,
        moves: &Moves,
        [firm, people]: [Field; 2],
    ) -> Links<SEATS> {
        let value = |field, row| self.state.get(field, row);
        let members = seat
            .sources
            .iter()
            .filter(|_| seat.actor.kind.is_household());
        Links::of(members.map(|&row| {
            let firm = match value(firm, row) {
                0 => 0,
                firm => moves.to(firm as usize - 1) as u32 + 1,
            };
            (firm, value(people, row) as u32)
        }))
    }

    fn homes(&self, seats: &[Seat], moves: &Moves) -> Vec<Homes> {
        seats
            .iter()
            .map(|seat| self.links(seat, moves, [Field::Landlord, Field::HousingAvailable]))
            .collect()
    }

    fn apart(&self) -> BTreeSet<usize> {
        let state = self.state;
        let config = self.from.config();
        let named = state
            .ownership
            .iter()
            .flat_map(|firm| firm.shares.iter().map(|share| share.household))
            .chain(config.research.iter().flat_map(|research| {
                let researchers = research.labs.iter().map(|lab| lab.researcher);
                researchers.chain(research.strikes.iter().map(|strike| strike.household))
            }))
            .collect::<BTreeSet<Identity>>();
        state
            .actors
            .iter()
            .enumerate()
            .filter(|(row, actor)| {
                actor.kind.is_household()
                    && (named.contains(&actor.identity)
                        || TIES.iter().any(|&tie| state.get(tie, *row) > 0))
            })
            .map(|(row, _)| row)
            .chain(
                state
                    .actors
                    .firm_indices()
                    .map(|firm| state.actors.at(firm).owner.0),
            )
            .collect()
    }

    fn residents(&self) -> Vec<Resident> {
        let state = self.state;
        let apart = self.apart();
        state
            .actors
            .iter()
            .enumerate()
            .filter(|(_, actor)| actor.kind.is_household())
            .map(|(row, _)| {
                let living = state.get(Field::LivingMembers, row) > 0;
                let settled = state.get(Field::EstateSettled, row);
                Resident {
                    row,
                    placement: match (apart.contains(&row), living) {
                        (false, true) => Placement::Together,
                        (false, false) if settled == EstateStatus::Transferred as u64 => {
                            Placement::Gone
                        }
                        _ => Placement::Apart,
                    },
                }
            })
            .collect()
    }

    fn member(&self, row: usize) -> Member<Kinship> {
        let state = self.state;
        let value = |field| state.get(field, row);
        let home = Home {
            position: state.actors.position(row),
            map_size: self.from.config().map_size,
        };
        let living = value(Field::LivingMembers);
        let wealth = Wealth(value(Field::Cash) / living.max(1));
        let person = AGE_FIELDS
            .into_iter()
            .position(|field| value(field) == 1)
            .filter(|_| living == 1);
        Member {
            traits: Traits::of(|attribute| match attribute {
                Kinship::Status => (value(Field::LandPlots) > 0).into(),
                Kinship::Ability => (2 * value(Field::EligibleWorkers) >= living).into(),
                Kinship::Region => value(Field::PropertyRegion),
                Kinship::District => home.district(),
                Kinship::Contract => 0,
                Kinship::Workplace if value(Field::LandPlots) > 0 => {
                    home.farm_workplace(value(Field::Job))
                }
                Kinship::Workplace => value(Field::Job),
                Kinship::Landlord => match self.into.config().staffs_by_crews() {
                    true => 0,
                    false => value(Field::Landlord),
                },
                Kinship::Wealth => wealth.doublings(),
                Kinship::Town => home.town(),
                Kinship::FineWealth => wealth.shopping_band(
                    self.into.config(),
                    value(Field::Bread) / living.max(1),
                    value(Field::FoodPrice),
                    row as u32,
                ),
                Kinship::Home => home.exact(),
                Kinship::Age => person.map_or(0, |band| band as u64 + 1),
                Kinship::Sex => person.map_or(0, |band| value(FEMALE_FIELDS[band])),
            }),
            order: row as u32,
            count: living as u32,
        }
    }

    fn seats(&self) -> Result<Vec<Seat>> {
        let state = self.state;
        let rows = self.into.population_rows();
        let opened = |row: usize| self.into.opening_actor(row).context("a row has no opening");
        let whole = |row: usize| Seat {
            actor: state.actors.at(row),
            standing: Standing::Whole,
            sources: vec![row],
        };
        let residents = self.residents();
        let placed = |placement: Placement| {
            residents
                .iter()
                .filter(move |resident| resident.placement == placement)
                .map(|resident| resident.row)
        };
        let (known, strangers) = placed(Placement::Apart).partition::<Vec<_>, _>(|&row| {
            self.into.row_of(state.actors.at(row).identity).is_some()
        });
        let homes = known
            .into_iter()
            .map(|source| {
                let actor = state.actors.at(source);
                let Row(row) = self
                    .into
                    .row_of(actor.identity)
                    .context("a kept person has no row")?;
                Ok(Placed {
                    row,
                    seat: Seat {
                        actor: Actor {
                            capacity: opened(row)?.capacity,
                            ..actor
                        },
                        ..whole(source)
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let taken = homes.iter().map(|home| home.row).collect::<BTreeSet<_>>();
        let free = (0..rows)
            .filter(|row| !taken.contains(row))
            .collect::<Vec<_>>();
        let config = self.into.config();
        let vacancies = config
            .groups
            .map_or(0, |groups| groups.vacancies(config.population_size()))
            .max(1) as usize;
        let room = free.len().saturating_sub(vacancies);
        let mut members = placed(Placement::Together)
            .map(|row| self.member(row))
            .collect::<Vec<_>>();
        let mut groups = grouped(&mut members, room.max(1))
            .into_iter()
            .map(|group| {
                let mut sources = group
                    .iter()
                    .map(|member| member.order as usize)
                    .collect::<Vec<_>>();
                sources.sort_unstable();
                sources
            })
            .collect::<Vec<_>>();
        groups.sort_unstable();
        let crowded = groups.split_off(groups.len().min(room));
        let (settled, vacant) = free.split_at(groups.len());
        let gone = placed(Placement::Gone).collect::<Vec<_>>();
        let shared = settled.iter().zip(groups).map(|(&row, sources)| {
            Ok(Placed {
                row,
                seat: Seat {
                    actor: Actor {
                        position: state.actors.position(sources[0]),
                        ..opened(row)?
                    },
                    standing: Standing::Shared,
                    sources,
                },
            })
        });
        let empty = vacant.iter().enumerate().map(|(turn, &row)| {
            Ok(Placed {
                row,
                seat: Seat {
                    actor: opened(row)?,
                    standing: Standing::Vacant,
                    sources: gone
                        .iter()
                        .copied()
                        .skip(turn)
                        .step_by(vacant.len())
                        .collect(),
                },
            })
        });
        let mut people = homes
            .into_iter()
            .map(Ok)
            .chain(shared)
            .chain(empty)
            .collect::<Result<Vec<_>>>()?;
        people.sort_unstable_by_key(|placed| placed.row);
        let next = self.next_identity(crowded.len())?;
        let overflow = crowded
            .into_iter()
            .zip(state.next_identity.actors_until(next))
            .map(|(sources, identity)| Seat {
                actor: Actor {
                    identity,
                    ..state.actors.at(sources[0])
                },
                standing: Standing::Shared,
                sources,
            });
        Ok(people
            .into_iter()
            .map(|placed| placed.seat)
            .chain(state.actors.firm_indices().map(whole))
            .chain(strangers.into_iter().map(whole))
            .chain(overflow)
            .collect())
    }

    fn next_identity(&self, count: usize) -> Result<super::NextIdentity> {
        self.state
            .next_identity
            .advanced(count)
            .context("actor identity capacity exhausted")
    }

    fn actors(&self, seats: &[Seat], moves: &Moves) -> ActorRows {
        seats
            .iter()
            .enumerate()
            .map(|(row, seat)| Actor {
                owner: Row(match seat.actor.kind.is_firm() {
                    true => moves.to(seat.actor.owner.0),
                    false => row,
                }),
                ..seat.actor
            })
            .collect()
    }

    fn rail_columns(scenario: &Scenario) -> usize {
        scenario.rail_geography().blocks(scenario.actors()) * RailCapacityField::COUNT
    }

    fn values(&self, seats: &[Seat], moves: &Moves) -> StateValues {
        let held = self.state.actors.len();
        let people = self.column(Field::LivingMembers as usize);
        let ring_end = self.from.layout().ring_end();
        let accounts = self.from.fields() - ring_end - Self::rail_columns(self.from);
        let tail = |scenario: &Scenario| scenario.fields() - accounts..scenario.fields();
        let sources = (0..ring_end).chain(tail(self.from));
        let targets = (0..ring_end).chain(tail(self.into));
        sources.zip(targets).fold(
            StateValues::zeroed(self.into.fields() * seats.len()),
            |mut values, (source, target)| {
                let merging = Merging::of(source);
                let column = self.state.values.read(source * held..(source + 1) * held);
                let merged = seats
                    .iter()
                    .enumerate()
                    .map(|(row, seat)| {
                        let value = seat.merged(merging, &column, &people);
                        match (merging, value) {
                            (Merging::Peer, peer) => moves.assigned(peer),
                            (Merging::Oneself, NOBODY) => NOBODY,
                            (Merging::Oneself, _) => row as u64,
                            (_, value) => value,
                        }
                    })
                    .collect::<Vec<_>>();
                values.write(target * seats.len(), &merged);
                values
            },
        )
    }

    fn column(&self, column: usize) -> Vec<u64> {
        let rows = self.state.actors.len();
        self.state.values.read(column * rows..(column + 1) * rows)
    }

    fn firm_records(&self, words: &[u32], width: usize, seats: &[Seat]) -> Vec<u32> {
        let blank = vec![0; width];
        let first = self.from.population_rows();
        match words.is_empty() {
            true => Vec::new(),
            false => seats[self.into.population_rows()..]
                .iter()
                .flat_map(|seat| {
                    seat.sources[0]
                        .checked_sub(first)
                        .map_or(blank.as_slice(), |firm| {
                            &words[firm * width..(firm + 1) * width]
                        })
                })
                .copied()
                .collect(),
        }
    }

    fn portfolios(&self, seats: &[Seat], moves: &Moves) -> Vec<u32> {
        let mut words = self.firm_records(&self.state.commercial_history, PORTFOLIO_WORDS, seats);
        words
            .chunks_exact_mut(PORTFOLIO_WORDS)
            .flat_map(|portfolio| {
                portfolio[PORTFOLIO_HEADER..TURNOVER].chunks_exact_mut(RELATIONSHIP_WORDS)
            })
            .filter(|contact| contact[GOOD] > 0)
            .for_each(|contact| contact[PEER] = moves.to(contact[PEER] as usize) as u32);
        words
    }

    fn state(&self) -> Result<State> {
        let seats = self.seats()?;
        let moves = Moves::of(&seats, self.state.actors.len());
        let chapters = self.from.config().chapters() as usize * CHAPTER_WORDS;
        let crowded = seats
            .iter()
            .filter(|seat| seat.actor.identity >= self.state.next_identity.actor())
            .count();
        let crews = self.crews(&seats, &moves);
        let homes = self.homes(&seats, &moves);
        let mut state = State {
            next_identity: self.next_identity(crowded)?,
            actors: self.actors(&seats, &moves),
            values: self.values(&seats, &moves),
            commercial_history: self.portfolios(&seats, &moves),
            chapters: self.firm_records(&self.state.chapters, chapters, &seats),
            purses: seats
                .iter()
                .flat_map(|seat| seat.savings(self.state).words().collect::<Vec<_>>())
                .take(self.into.purses(seats.len()) * PURSE_WORDS)
                .collect(),
            crews: crews::words(&crews, &homes, self.into.crews(seats.len())),
            ..self.state.clone()
        };
        crews::report(&crews, &mut state);
        homes
            .iter()
            .enumerate()
            .filter(|(row, _)| !state.crews.is_empty() && seats[*row].actor.kind.is_household())
            .map(|(row, homes)| (row, homes.main().into(), homes.count()))
            .collect::<Vec<_>>()
            .into_iter()
            .for_each(|(row, landlord, homes)| {
                state.set(Field::Landlord, row, landlord);
                state.set(Field::HousingAvailable, row, homes);
            });
        seats
            .iter()
            .enumerate()
            .filter(|(_, seat)| seat.actor.kind.is_household())
            .for_each(|(row, seat)| {
                let rounds: Rounds =
                    self.links(seat, &moves, [Field::Miller, Field::LivingMembers]);
                rounds.settle(&mut state, row);
            });
        let merged = |row: &usize| seats[*row].standing != Standing::Whole;
        (0..seats.len()).filter(merged).for_each(|row| {
            FINISHED
                .into_iter()
                .for_each(|field| state.set(field, row, 0));
        });
        let shared = |row: &usize| seats[*row].standing == Standing::Shared;
        (0..seats.len()).filter(shared).for_each(|row| {
            let Position { x, y } = seats[row].actor.position;
            state.set(Field::MoveX, row, x.into());
            state.set(Field::MoveY, row, y.into());
        });
        let geography = self.into.rail_geography();
        (geography == self.from.rail_geography())
            .then_some(())
            .context("the grouped world has other railways")?;
        (0..geography.regions.len())
            .flat_map(|region| RailCapacityField::ALL.map(|field| (field, region)))
            .for_each(|(field, region)| {
                let place = |scenario, state| geography.coordinate(scenario, state, field, region);
                let held = self.state.values.at(place(self.from, self.state));
                let position = place(self.into, &state);
                state.values.set(position, held);
            });
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CREW_SEATS, CREW_WORDS, Detail, Economy, Experiment, SEAT_WORDS, StateAudit};

    fn ungrouped(people: u32) -> Result<Scenario> {
        Scenario::for_people(
            people,
            Detail::from(GroupTarget::EACH),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )
    }

    fn total(state: &State, column: usize) -> u64 {
        let rows = state.actors.len();
        state
            .values
            .read(column * rows..(column + 1) * rows)
            .iter()
            .sum()
    }

    #[test]
    fn groups_keep_every_amount_and_every_firm() -> Result<()> {
        let scenario = ungrouped(20_000)?;
        let alone = scenario.initial()?;
        [2_000, 200].into_iter().try_for_each(|groups| {
            let groups = GroupTarget::at_least_one(groups);
            let Compressed { scenario, state } = Compressed::new(&scenario, &alone, groups)?;
            StateAudit::new(&scenario, &state)?;
            assert!(state.actors.len() < alone.actors.len() / 4);
            assert_eq!(state.actors.firms(), alone.actors.firms());
            Field::ALL
                .into_iter()
                .map(|field| field as usize)
                .filter(|&column| Merging::of(column) == Merging::Sum)
                .filter(|&column| !FINISHED.iter().any(|&field| field as usize == column))
                .for_each(|column| {
                    assert_eq!(
                        total(&state, column),
                        total(&alone, column),
                        "{:?}",
                        Field::ALL[column]
                    );
                });
            Ok(())
        })
    }

    #[test]
    fn owners_keep_their_firms_and_workers_their_employers() -> Result<()> {
        let scenario = ungrouped(20_000)?;
        let alone = scenario.initial()?;
        let Compressed { state, .. } =
            Compressed::new(&scenario, &alone, GroupTarget::at_least_one(1_000))?;
        let owners = |state: &State| {
            state
                .actors
                .firm_indices()
                .map(|firm| state.actors.at(firm))
                .map(|firm| (firm.identity, state.actors.at(firm.owner.0).identity))
                .collect::<Vec<_>>()
        };
        assert_eq!(owners(&state), owners(&alone));
        let staff = |state: &State, jobs: Vec<(usize, u64)>| {
            jobs.into_iter()
                .fold(BTreeMap::new(), |mut staff, (firm, workers)| {
                    *staff.entry(state.actors.at(firm).identity).or_insert(0) += workers;
                    staff
                })
        };
        let seated = state
            .crews
            .chunks_exact(CREW_WORDS)
            .flat_map(|crew| crew[..CREW_SEATS * SEAT_WORDS].chunks_exact(SEAT_WORDS))
            .filter(|seat| seat[0] > 0)
            .map(|seat| (seat[0] as usize - 1, u64::from(seat[1])))
            .collect();
        let working = (0..alone.actors.len())
            .filter_map(|row| {
                let firm = alone.assigned(Field::Job, row).row()?;
                Some((firm, alone.get(Field::EligibleWorkers, row)))
            })
            .filter(|&(_, workers)| workers > 0)
            .collect();
        assert_eq!(staff(&state, seated), staff(&alone, working));
        Ok(())
    }

    #[test]
    fn somebody_who_died_after_work_leaves_an_empty_row() -> Result<()> {
        let scenario = ungrouped(20_000)?;
        let mut alone = scenario.initial()?;
        let owners = alone
            .actors
            .firm_indices()
            .map(|firm| alone.actors.at(firm).owner.0)
            .collect::<BTreeSet<_>>();
        let worker = (0..scenario.population_rows())
            .filter(|row| !owners.contains(row))
            .find(|&row| alone.assigned(Field::Job, row).row().is_some())
            .context("nobody works")?;
        let employer = alone.get(Field::Job, worker);
        [
            (Field::Employer, employer),
            (Field::Employed, 1),
            (Field::Hours, 480),
            (Field::LivingMembers, 0),
            (Field::EligibleWorkers, 0),
            (Field::EstateSettled, EstateStatus::Transferred as u64),
        ]
        .into_iter()
        .for_each(|(field, value)| alone.set(field, worker, value));
        let groups = GroupTarget::at_least_one(1_000);
        let Compressed { state, .. } = Compressed::new(&scenario, &alone, groups)?;
        let empty = (0..state.actors.len())
            .filter(|&row| state.actors.kind(row).is_household())
            .filter(|&row| state.get(Field::LivingMembers, row) == 0)
            .collect::<Vec<_>>();
        assert!(!empty.is_empty());
        empty.into_iter().for_each(|row| {
            FINISHED
                .into_iter()
                .for_each(|field| assert_eq!(state.get(field, row), 0, "{field:?}"));
        });
        Ok(())
    }

    #[test]
    fn a_grouped_world_is_not_compressed_again() -> Result<()> {
        let scenario = ungrouped(20_000)?;
        let groups = GroupTarget::at_least_one(500);
        let Compressed { scenario, state } =
            Compressed::new(&scenario, &scenario.initial()?, groups)?;
        assert!(Compressed::new(&scenario, &state, groups).is_err());
        Ok(())
    }
}
