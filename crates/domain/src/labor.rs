use super::codes::{StateCode, word_codes};
use super::policy::policy_document;
use super::{ActorKind, Field, PerMille};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fmt;

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum UnionStanding {
    Working = 0,
    Striking = 1 => STRIKING_WORD,
    Blacklisted = 2 => BLACKLISTED_WORD,
}
}

impl StateCode for UnionStanding {
    const FIELD: Field = Field::UnionStanding;
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Dispute {
    Peace = 0 => PEACE_WORD,
    Strike = 1 => STRIKE_WORD,
    Agreement = 2 => AGREEMENT_WORD,
    Defeat = 3 => DEFEAT_WORD,
}
}

impl StateCode for Dispute {
    const FIELD: Field = Field::Dispute;
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum EmployerTactic {
    Tolerate = 0 => TOLERATE_WORD,
    Bust = 1 => BUST_WORD,
    Strikebreak = 2,
    Murder = 3,
}
}

impl StateCode for EmployerTactic {
    const FIELD: Field = Field::EmployerTactic;
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub enum LaborInspection {
    Worker {
        standing: UnionStanding,
        union_members: u64,
        workers: u64,
        grievance: u64,
    },
    Employer {
        dispute: Dispute,
        days: u64,
        tactic: EmployerTactic,
        union_members: u64,
        struck_firms: u64,
        agreed_firms: u64,
        workforce: u64,
        strike_fund: u64,
    },
}

impl LaborInspection {
    pub(super) fn read(kind: ActorKind, value: impl Fn(Field) -> u64) -> Result<Self> {
        Ok(match kind {
            ActorKind::Household => Self::Worker {
                standing: value(Field::UnionStanding).try_into()?,
                union_members: value(Field::UnionMembers),
                workers: value(Field::EligibleWorkers).max(1),
                grievance: value(Field::Grievance),
            },
            ActorKind::Firm(_) => Self::Employer {
                dispute: value(Field::Dispute).try_into()?,
                days: value(Field::DisputeDays),
                tactic: value(Field::EmployerTactic).try_into()?,
                union_members: value(Field::UnionMembers),
                struck_firms: value(Field::StruckFirms),
                agreed_firms: value(Field::AgreedFirms),
                workforce: value(Field::Workforce),
                strike_fund: value(Field::StrikeFund),
            },
        })
    }
}

impl fmt::Display for LaborInspection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Worker {
                standing,
                union_members,
                workers,
                grievance,
            } => {
                let standing = match standing {
                    UnionStanding::Working => "At work or looking for it",
                    UnionStanding::Striking => "On strike",
                    UnionStanding::Blacklisted => "Blacklisted by employers",
                };
                write!(
                    formatter,
                    "{standing} | union {union_members} of {workers} workers | grievance {grievance}/1000"
                )
            }
            Self::Employer {
                dispute,
                days,
                tactic,
                union_members,
                struck_firms,
                agreed_firms,
                workforce,
                strike_fund,
            } => {
                let tactic = match tactic {
                    EmployerTactic::Tolerate => "tolerates the union",
                    EmployerTactic::Bust => "busts the union",
                    EmployerTactic::Strikebreak => "hires strikebreakers",
                    EmployerTactic::Murder => "has union members killed",
                };
                match dispute {
                    Dispute::Peace => write!(formatter, "No labor dispute"),
                    Dispute::Strike => write!(formatter, "On strike for {days} days"),
                    Dispute::Agreement => {
                        write!(formatter, "Union agreement, {days} days left")
                    }
                    Dispute::Defeat => write!(formatter, "Strike broken, {days} days to settle"),
                }?;
                write!(
                    formatter,
                    " | owner {tactic}\nUnion {union_members} of {workforce} workers | firms on strike {struck_firms}, under agreement {agreed_firms} | strike fund {strike_fund}"
                )
            }
        }
    }
}

pub const CHAPTER_WORDS: usize = 4;

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "LaborRelationsDocument")]
    pub struct LaborRelations from #[serde(deny_unknown_fields)] LaborRelationsDocument {
        pub organizing: PerMille,
        pub militancy: PerMille,
        pub recognition: PerMille,
        pub demand: PerMille,
        pub agreement_days: u32,
        pub dues: PerMille,
        pub hostile_owners: PerMille,
        pub informers: PerMille,
        pub blacklist_days: u32,
        pub ruthless_owners: PerMille,
        pub compensation_days: u32,
    }
}

impl Default for LaborRelations {
    fn default() -> Self {
        Self {
            organizing: PerMille::literal(200),
            militancy: PerMille::literal(350),
            recognition: PerMille::literal(500),
            demand: PerMille::literal(100),
            agreement_days: 90,
            dues: PerMille::literal(20),
            hostile_owners: PerMille::literal(990),
            informers: PerMille::literal(20),
            blacklist_days: 28,
            ruthless_owners: PerMille::literal(400),
            compensation_days: 365,
        }
    }
}

impl LaborRelations {
    fn checked(self) -> Result<Self> {
        let admitted = [
            self.recognition > PerMille::ZERO,
            self.demand > PerMille::ZERO,
            (1..=365).contains(&self.agreement_days),
            self.dues <= PerMille::literal(100),
            self.ruthless_owners <= self.hostile_owners,
            (1..=365).contains(&self.blacklist_days),
            self.compensation_days <= 3650,
        ];
        admitted
            .into_iter()
            .all(std::convert::identity)
            .then_some(self)
            .context("labor relations need a recognition share, a wage demand, terms of 1 to 365 days, dues up to 100 per mille and no more ruthless owners than hostile ones")
    }
}

#[cfg(test)]
mod tests {
    use super::LaborRelations;
    use serde_json::json;

    #[test]
    fn labor_relations_round_trip_and_reject_impossible_terms() {
        let document = serde_json::to_value(LaborRelations::default()).unwrap();
        assert_eq!(
            serde_json::from_value::<LaborRelations>(document.clone()).unwrap(),
            LaborRelations::default()
        );
        for (field, value) in [
            ("recognition", 0),
            ("demand", 0),
            ("agreement_days", 0),
            ("agreement_days", 366),
            ("dues", 101),
            ("ruthless_owners", 991),
            ("blacklist_days", 0),
            ("compensation_days", 3651),
        ] {
            let mut invalid = document.clone();
            invalid[field] = json!(value);
            assert!(
                serde_json::from_value::<LaborRelations>(invalid).is_err(),
                "{field} {value}"
            );
        }
    }
}
