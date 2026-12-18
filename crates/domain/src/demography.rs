use super::codes::{Counts, word_codes};
use super::policy::policy_document;
use super::{
    Field, Good, Identity, PerMille, State, enterprise::EnterpriseState, legislation::Statute,
    shifts::MAXIMUM_WORKDAY,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub use super::calendar::DAYS_PER_YEAR;
pub const PROBABILITY_SCALE: u64 = 1_000_000_000_000;
pub const ADOLESCENCE_YEARS: u32 = 15;
pub const ADOLESCENCE_DAYS: u32 = ADOLESCENCE_YEARS * DAYS_PER_YEAR;
pub const FERTILITY_END_DAYS: u32 = 45 * DAYS_PER_YEAR;
pub const WORKFORCE_DITHER: u64 = 0x9E37_79B1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortWorkforce {
    pub children: u64,
    pub young: u64,
    pub older: u64,
}

impl CohortWorkforce {
    pub fn of(state: &State, row: usize, working_age_days: u32, retirement_days: u32) -> Self {
        let middle = FERTILITY_END_DAYS.min(retirement_days);
        let early = u64::from(ADOLESCENCE_DAYS - working_age_days.min(ADOLESCENCE_DAYS));
        let late = u64::from(
            (working_age_days.max(ADOLESCENCE_DAYS) - ADOLESCENCE_DAYS)
                .min(middle - ADOLESCENCE_DAYS),
        );
        let children = state.get(Field::Children, row);
        let young = state.get(Field::YoungAdults, row);
        let child_span = u64::from(ADOLESCENCE_DAYS - DAYS_PER_YEAR);
        let adult_span = u64::from((middle - ADOLESCENCE_DAYS).max(1));
        let dither = row as u64 * WORKFORCE_DITHER;
        Self {
            children: (children * early + dither % child_span) / child_span,
            young: young - (young * late + dither % adult_span) / adult_span,
            older: state.get(Field::OlderAdults, row),
        }
    }

    pub fn total(self) -> u64 {
        self.children + self.young + self.older
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgeShare {
    pub years: u32,
    pub per_mille: u32,
}

pub const STARTING_AGES: [AgeShare; 5] = [
    AgeShare {
        years: 0,
        per_mille: 29,
    },
    AgeShare {
        years: 7,
        per_mille: 332,
    },
    AgeShare {
        years: 28,
        per_mille: 450,
    },
    AgeShare {
        years: 54,
        per_mille: 144,
    },
    AgeShare {
        years: 72,
        per_mille: 45,
    },
];

const AGE_DRAW_STRIDE: u32 = 619;

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum DeathCause {
    Background = 1,
    Occupational = 2,
    Famine = 3,
    Cold = 4,
    Violence = 5,
}
}

impl DeathCause {
    pub const fn field(self) -> Field {
        match self {
            Self::Background => Field::BackgroundDeaths,
            Self::Occupational => Field::OccupationalDeaths,
            Self::Famine => Field::FamineDeaths,
            Self::Cold => Field::ColdDeaths,
            Self::Violence => Field::ViolentDeaths,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum LivingState {
    Living,
    Deceased { day: u64, cause: DeathCause },
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Sex {
    Female = 0,
    Male = 1,
}
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct PersonIdentity(pub u64);

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PersonSeed {
    pub identity: PersonIdentity,
    pub household: Identity,
    pub age_days: u32,
    pub sex: Sex,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Person {
    pub identity: PersonIdentity,
    pub household: Identity,
    pub age_days: u32,
    pub sex: Sex,
    pub state: LivingState,
    pub employer: Option<Identity>,
    pub work_minutes: u32,
    pub fatigue: u32,
    pub famine_exposure: u32,
    #[serde(default)]
    pub cold_exposure: u32,
    pub birth_cooldown: u32,
}

policy_document! {
    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "MortalityDocument")]
    pub struct MortalityProfile from #[serde(deny_unknown_fields)] MortalityDocument {
        pub version: u32,
        pub name: String,
        pub sources: Vec<String>,
        pub background_annual_ppm: [u32; 5],
        #[serde(deserialize_with = "super::industry::goods_array")]
        pub occupational_annual_ppm: [u32; Good::COUNT],
        #[serde(default = "default_medical_annual_ppm")]
        pub medical_annual_ppm: u32,
        pub reference_work_minutes_per_year: u32,
        pub famine_daily_ppm_at_thirty_days: u32,
        pub famine_vulnerability_per_mille: [u32; 5],
        pub exposure_recovery_per_day: u32,
        #[serde(default = "default_cold_daily_ppm")]
        pub cold_daily_ppm_at_seven_days: u32,
        #[serde(default = "default_cold_vulnerability")]
        pub cold_vulnerability_per_mille: [u32; 5],
    }
}

fn default_medical_annual_ppm() -> u32 {
    500
}

fn default_cold_daily_ppm() -> u32 {
    1000
}

fn default_cold_vulnerability() -> [u32; 5] {
    [2000, 1500, 1000, 1200, 2000]
}

impl Default for MortalityProfile {
    fn default() -> Self {
        Self {
            version: 1,
            name: "Generic industrial transition v1 (estimated)".into(),
            sources: vec![
                "https://api.parliament.uk/historic-hansard/lords/1900/jun/28/railways-prevention-of-accidents-bill".into(),
                "https://www.populationspast.org/about/".into(),
            ],
            background_annual_ppm: [150_000, 15_000, 6_000, 15_000, 80_000],
            occupational_annual_ppm: [300, 200, 200, 960, 1280, 200, 300, 100, 100, 100, 500, 200, 200, 300, 300, 200, 600, 0, 200, 960, 100, 200, 300],
            medical_annual_ppm: default_medical_annual_ppm(),
            reference_work_minutes_per_year: 300 * 480,
            famine_daily_ppm_at_thirty_days: 20_000,
            famine_vulnerability_per_mille: [2000, 1500, 1000, 1200, 2000],
            exposure_recovery_per_day: 500,
            cold_daily_ppm_at_seven_days: default_cold_daily_ppm(),
            cold_vulnerability_per_mille: default_cold_vulnerability(),
        }
    }
}

impl TryFrom<MortalityDocument> for MortalityProfile {
    type Error = anyhow::Error;

    fn try_from(document: MortalityDocument) -> Result<Self> {
        let profile = document.policy();
        let admitted = [
            profile.version == 1,
            !profile.name.is_empty(),
            !profile.sources.is_empty(),
            profile
                .background_annual_ppm
                .iter()
                .all(|&rate| rate <= 1_000_000),
            profile
                .occupational_annual_ppm
                .iter()
                .all(|&rate| rate <= 1_000_000),
            profile.medical_annual_ppm <= 1_000_000,
            (1..=525_600).contains(&profile.reference_work_minutes_per_year),
            profile.famine_daily_ppm_at_thirty_days <= 100_000,
            profile
                .famine_vulnerability_per_mille
                .iter()
                .all(|&rate| rate <= 4000),
            profile.exposure_recovery_per_day <= 30_000,
            profile.cold_daily_ppm_at_seven_days <= 100_000,
            profile
                .cold_vulnerability_per_mille
                .iter()
                .all(|&rate| rate <= 4000),
        ];
        admitted
            .into_iter()
            .all(std::convert::identity)
            .then_some(profile)
            .context("invalid mortality profile version, units, or rates")
    }
}

policy_document! {
    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "DemographicDocument")]
    pub struct DemographicPolicy from #[serde(deny_unknown_fields)] DemographicDocument {
        pub initial_household_members: u32,
        pub retirement_age_years: u32,
        pub annual_births_per_million_fertile_women: u32,
        pub birth_spacing_days: u32,
        pub food_requirement_per_mille: [u32; 5],
        pub work_food_per_mille: PerMille,
        pub mortality: MortalityProfile,
        #[serde(default)]
        pub people: Vec<PersonSeed>,
    }
}

impl Default for DemographicPolicy {
    fn default() -> Self {
        Self {
            initial_household_members: 1,
            retirement_age_years: 65,
            annual_births_per_million_fertile_women: 120_000,
            birth_spacing_days: 365,
            food_requirement_per_mille: [400, 700, 1000, 1000, 900],
            work_food_per_mille: PerMille::literal(250),
            mortality: MortalityProfile::default(),
            people: Vec::new(),
        }
    }
}

impl TryFrom<DemographicDocument> for DemographicPolicy {
    type Error = anyhow::Error;

    fn try_from(document: DemographicDocument) -> Result<Self> {
        let policy = document.policy();
        let valid = [
            (1..=8).contains(&policy.initial_household_members),
            (40..=90).contains(&policy.retirement_age_years),
            policy.annual_births_per_million_fertile_women <= 1_000_000,
            (270..=3650).contains(&policy.birth_spacing_days),
            policy
                .food_requirement_per_mille
                .iter()
                .all(|&need| (1..=2000).contains(&need)),
        ];
        valid
            .into_iter()
            .all(std::convert::identity)
            .then_some(policy)
            .context("invalid demographic ages, fertility, or food requirements")
    }
}

impl DemographicPolicy {
    pub fn starting_ages(&self, people: u32, draw: u32) -> [u32; 5] {
        let phase = u64::from(draw.wrapping_mul(AGE_DRAW_STRIDE) % 1000);
        let people = u64::from(people);
        STARTING_AGES
            .iter()
            .scan(0u64, |cumulative, share| {
                let before = (people * *cumulative + phase) / 1000;
                *cumulative += u64::from(share.per_mille);
                let after = (people * *cumulative + phase) / 1000;
                Some((
                    self.cohort_band(share.years * DAYS_PER_YEAR),
                    (after - before) as u32,
                ))
            })
            .fold([0; 5], |mut bands, (band, count)| {
                bands[band] += count;
                bands
            })
    }

    pub fn adult_ages(&self, people: u32, draw: u32) -> [u32; 5] {
        let band = self.cohort_band((20 + draw % 25) * DAYS_PER_YEAR);
        std::array::from_fn(|index| match index == band {
            true => people,
            false => 0,
        })
    }

    pub fn starting_food_per_mille(&self) -> u64 {
        STARTING_AGES
            .iter()
            .map(|share| {
                let band = self.cohort_band(share.years * DAYS_PER_YEAR);
                let work = match band {
                    2 | 3 => self.work_food_per_mille.get(),
                    _ => 0,
                };
                u64::from(share.per_mille) * u64::from(self.food_requirement_per_mille[band] + work)
            })
            .sum::<u64>()
            .div_ceil(1000)
    }

    pub fn starting_workers_per_mille(&self) -> u64 {
        STARTING_AGES
            .iter()
            .filter(|share| matches!(self.cohort_band(share.years * DAYS_PER_YEAR), 2 | 3))
            .map(|share| u64::from(share.per_mille))
            .sum()
    }

    pub fn cohort_band(&self, age_days: u32) -> usize {
        let years = age_days / DAYS_PER_YEAR;
        match years {
            0 => 0,
            age if age < ADOLESCENCE_YEARS => 1,
            age if age >= self.retirement_age_years => 4,
            1..45 => 2,
            _ => 3,
        }
    }
    pub fn initial(&self, state: &State) -> Result<Vec<Person>> {
        let seeds = match self.people.as_slice() {
            [] => state
                .actors
                .iter()
                .filter(|actor| actor.kind.is_household())
                .map(|actor| actor.identity)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .enumerate()
                .flat_map(|(index, household)| {
                    (0..self.initial_household_members).map(move |member| PersonSeed {
                        identity: PersonIdentity(
                            state.next_identity.word()
                                + index as u64 * u64::from(self.initial_household_members)
                                + u64::from(member),
                        ),
                        household,
                        age_days: match member {
                            0..=1 => (20 + index as u32 % 25) * DAYS_PER_YEAR,
                            _ => (3 + (index as u32 + member * 3) % 12) * DAYS_PER_YEAR,
                        },
                        sex: match (index + member as usize) % 2 {
                            0 => Sex::Female,
                            _ => Sex::Male,
                        },
                    })
                })
                .collect(),
            people => people.to_vec(),
        };
        self.seeded(state, seeds)
    }
    pub fn seeded(&self, state: &State, seeds: Vec<PersonSeed>) -> Result<Vec<Person>> {
        let households = state
            .actors
            .iter()
            .enumerate()
            .filter(|(_, actor)| actor.kind.is_household())
            .map(|(index, actor)| (actor.identity, state.get(Field::Fatigue, index) as u32))
            .collect::<BTreeMap<_, _>>();
        let identities = seeds
            .iter()
            .map(|person| person.identity.0)
            .collect::<BTreeSet<_>>();
        let actors = state
            .actors
            .iter()
            .map(|actor| actor.identity.0)
            .collect::<BTreeSet<_>>();
        let valid = seeds.iter().all(|person| {
            households.contains_key(&person.household)
                && person.age_days <= 150 * DAYS_PER_YEAR
                && (1..u64::MAX).contains(&person.identity.0)
        }) && identities.len() == seeds.len()
            && identities.is_disjoint(&actors);
        valid
            .then(|| {
                seeds
                    .into_iter()
                    .map(|seed| Person {
                        identity: seed.identity,
                        household: seed.household,
                        age_days: seed.age_days,
                        sex: seed.sex,
                        state: LivingState::Living,
                        employer: None,
                        work_minutes: 0,
                        fatigue: households[&seed.household],
                        famine_exposure: 0,
                        cold_exposure: 0,
                        birth_cooldown: 0,
                    })
                    .collect()
            })
            .context("person identities, ages, or household membership are invalid")
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Occupation {
    Farmer = 0,
    WageWorker = 1,
    Owner = 2,
    Unemployed = 3,
    Dependent = 4,
    OtherAdult = 5,
    MedicalOfficer = 6,
}
}

impl Occupation {
    pub fn label(self) -> &'static str {
        match self {
            Self::Farmer => "Farmers",
            Self::WageWorker => "Wage workers",
            Self::Owner => "Owners",
            Self::Unemployed => "Unemployed",
            Self::Dependent => "Dependents",
            Self::OtherAdult => "Other adults",
            Self::MedicalOfficer => "Medical officers",
        }
    }
}

pub type OccupationCounts = Counts<Occupation, { Occupation::ALL.len() }>;
pub type DeathCounts = Counts<DeathCause, { DeathCause::ALL.len() }>;

#[derive(Clone, Debug, Default, Serialize, PartialEq, Eq)]
pub struct PopulationObservation {
    pub occupations: OccupationCounts,
    pub living: u64,
    pub dependents: u64,
    pub births: u64,
    pub deaths: DeathCounts,
    pub work_minutes: u64,
    pub famine_exposure: u64,
    pub cold_exposure: u64,
}

impl PopulationObservation {
    pub fn unemployment_rate(&self) -> Option<f64> {
        let unemployed = self.occupations[Occupation::Unemployed];
        let workforce = unemployed
            + self.occupations[Occupation::WageWorker]
            + self.occupations[Occupation::MedicalOfficer];
        match workforce {
            0 => None,
            count => Some(100.0 * unemployed as f64 / count as f64),
        }
    }

    pub fn for_scenario(state: &State, scenario: &super::Scenario) -> Self {
        match scenario.demographic_records() {
            super::DemographicRecords::Cohorts => {
                CohortPopulation::observation(state, &scenario.config().demography)
            }
            super::DemographicRecords::Registry => {
                Self::individual_observation(state, &scenario.config().demography)
            }
        }
    }

    fn individual_observation(state: &State, policy: &DemographicPolicy) -> Self {
        let households = state
            .actors
            .iter()
            .enumerate()
            .map(|(index, actor)| (actor.identity, index))
            .collect::<HashMap<_, _>>();
        state.people.iter().enumerate().fold(
            Self {
                births: state.people.len() as u64 - state.initial_population,
                ..Self::default()
            },
            |mut observation, (index, person)| {
                match person.state {
                    LivingState::Living => {
                        observation.living += 1;
                        let household = households[&person.household];
                        let selected = state.get(Field::Worker, household) == index as u64;
                        let owner = owns_open_firm(state, household);
                        let category = match () {
                            _ if person.age_days
                                < state.legislation.setting(Statute::ChildLabor)
                                    * DAYS_PER_YEAR
                                || person.age_days
                                    >= policy.retirement_age_years * DAYS_PER_YEAR =>
                            {
                                Occupation::Dependent
                            }
                            _ if selected && state.get(Field::MedicalOfficers, household) > 0 => {
                                Occupation::MedicalOfficer
                            }
                            _ if selected && owner => Occupation::Owner,
                            _ if selected && state.get(Field::LandPlots, household) > 0 => {
                                Occupation::Farmer
                            }
                            _ if person.employer.is_some() => Occupation::WageWorker,
                            _ if selected => Occupation::Unemployed,
                            _ => Occupation::OtherAdult,
                        };
                        observation.occupations[category] += 1;
                        observation.dependents += u64::from(category == Occupation::Dependent);
                    }
                    LivingState::Deceased { cause, .. } => observation.deaths[cause] += 1,
                }
                observation.work_minutes += u64::from(person.work_minutes);
                observation.famine_exposure += u64::from(person.famine_exposure);
                observation.cold_exposure += u64::from(person.cold_exposure);
                observation
            },
        )
    }
}

fn owns_open_firm(state: &State, household: usize) -> bool {
    state
        .assigned(Field::InvestmentFirm, household)
        .row()
        .is_some_and(|firm| {
            state.get(Field::EnterpriseStatus, firm) < u64::from(EnterpriseState::Closed)
        })
}

pub struct PersonRegistry;

impl PersonRegistry {
    pub fn new(state: &State) -> Result<Self> {
        let actors = state
            .actors
            .iter()
            .map(|actor| (actor.identity, actor.kind))
            .collect::<HashMap<_, _>>();
        let mut identities = actors
            .keys()
            .map(|identity| identity.0)
            .collect::<HashSet<_>>();
        let valid = state.people.iter().all(|person| {
            let living_state = match person.state {
                LivingState::Living => true,
                LivingState::Deceased { day, .. } => (1..=state.day).contains(&day),
            };
            identities.insert(person.identity.0)
                && person.identity.0 > 0
                && person.identity < state.next_identity.person()
                && actors
                    .get(&person.household)
                    .is_some_and(|kind| kind.is_household())
                && person.age_days <= 150 * DAYS_PER_YEAR
                && person.fatigue <= 1000
                && person.work_minutes <= MAXIMUM_WORKDAY
                && person.famine_exposure <= 365_000
                && person.cold_exposure <= 365_000
                && person
                    .employer
                    .is_none_or(|identity| actors.get(&identity).is_some_and(|kind| kind.is_firm()))
                && living_state
        });
        (valid
            && state.initial_population <= state.people.len() as u64
            && actors.len() == state.actors.len())
        .then_some(Self)
        .context("invalid person registry identity, membership, mortality, or time budget")
    }
}

pub const AGE_FIELDS: [Field; 5] = {
    use super::Field::*;
    [Infants, Children, YoungAdults, OlderAdults, Seniors]
};

pub const FEMALE_FIELDS: [Field; 5] = {
    use super::Field::*;
    [
        FemaleInfants,
        FemaleChildren,
        FemaleYoungAdults,
        FemaleOlderAdults,
        FemaleSeniors,
    ]
};

pub struct CohortPopulation;

impl CohortPopulation {
    pub fn new(state: &State) -> Result<Self> {
        use super::Field::*;
        let mut registry = 0u128;
        let mut births = 0u128;
        for (row, actor) in state.actors.iter().enumerate() {
            let living = AGE_FIELDS
                .into_iter()
                .map(|field| u128::from(state.get(field, row)))
                .sum::<u128>();
            let deaths = DeathCause::ALL
                .into_iter()
                .map(|cause| u128::from(state.get(cause.field(), row)))
                .sum::<u128>();
            let born = u128::from(state.get(CohortBirths, row));
            let valid = state.people.is_empty()
                && living == u128::from(state.get(LivingMembers, row))
                && AGE_FIELDS
                    .into_iter()
                    .zip(FEMALE_FIELDS)
                    .all(|(age, female)| state.get(female, row) <= state.get(age, row))
                && state.get(RecoveringMothers, row) <= state.get(FemaleYoungAdults, row)
                && (actor.kind.is_household() || living + deaths + born == 0)
                && state.get(CohortColdExposure, row) <= 365_000
                && state.get(CohortFamineExposure, row) <= 365_000;
            valid.then_some(()).with_context(|| {
                format!("invalid demographic counts in cohort {}", actor.identity)
            })?;
            registry += living + deaths;
            births += born;
        }
        let identities = state.actors.identities().iter().collect::<HashSet<_>>();
        (registry == u128::from(state.initial_population) + births
            && identities.len() == state.actors.len())
        .then_some(Self)
        .context("cohort births, deaths and living population do not balance")
    }

    fn observation(state: &State, policy: &DemographicPolicy) -> PopulationObservation {
        use super::Field::*;
        let working_age = state.legislation.setting(Statute::ChildLabor) * DAYS_PER_YEAR;
        let retirement = policy.retirement_age_years * DAYS_PER_YEAR;
        let mut total = PopulationObservation::default();
        for (row, _) in state
            .actors
            .iter()
            .enumerate()
            .filter(|(_, actor)| actor.kind.is_household())
        {
            let value = |field| state.get(field, row);
            let living = value(LivingMembers);
            let workforce = CohortWorkforce::of(state, row, working_age, retirement).total();
            let officers = value(MedicalOfficers).min(workforce);
            let adults = workforce - officers;
            let dependents = living - workforce;
            let owner = u64::from(adults > 0 && owns_open_firm(state, row));
            let farmers = match value(LandPlots) {
                0 => 0,
                _ => adults - owner,
            };
            let paid = value(Employed).min(adults - owner - farmers);
            [
                (Occupation::Farmer, farmers),
                (Occupation::WageWorker, paid),
                (Occupation::Owner, owner),
                (Occupation::Unemployed, adults - owner - farmers - paid),
                (Occupation::Dependent, dependents),
                (Occupation::MedicalOfficer, officers),
            ]
            .into_iter()
            .for_each(|(occupation, count)| total.occupations[occupation] += count);
            total.living += living;
            total.dependents += dependents;
            total.births += value(CohortBirths);
            DeathCause::ALL
                .into_iter()
                .for_each(|cause| total.deaths[cause] += value(cause.field()));
            total.work_minutes +=
                value(Hours) + value(MedicalMinutes) + value(HomeMinutes) + value(CartageMinutes);
            total.famine_exposure += living * value(CohortFamineExposure);
            total.cold_exposure += living * value(CohortColdExposure);
        }
        total
    }
}
