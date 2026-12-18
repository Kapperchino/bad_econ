use super::{demography::ADOLESCENCE_YEARS, shifts::MAXIMUM_WORKDAY};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SETTING_SCALE: u32 = 1000;
pub const VOLUNTARY_SAFETY: u32 = 750;
pub const CARE_MINUTES_PER_HEAD: u32 = 10;
pub const HEALTH_MORTALITY_EFFECT: u32 = 500;

enumerated! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Statute {
        MinimumWage,
        WorkdayLimit,
        ChildLabor,
        LaborProtection,
        UnionProtection,
        IncomeTax,
        CorporateTax,
        PoorRate,
        PoorRelief,
        IncomeFloor,
        Pensions,
        UnemploymentBenefit,
        Healthcare,
    }
}

enumerated! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Chapter {
        Labor,
        Revenue,
        Welfare,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measure {
    WagePerMinute,
    Workday,
    Years,
    PerMille,
    Days,
    PerHead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Scale {
    pub least: u32,
    pub most: u32,
    pub step: u32,
    pub customary: u32,
    pub measure: Measure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "BTreeMap<Statute, u32>", into = "BTreeMap<Statute, u32>")]
pub struct Legislation {
    settings: [u32; Statute::COUNT],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Amendment {
    statute: Statute,
    setting: u32,
}

impl Statute {
    pub const COUNT: usize = Self::ALL.len();

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn scale(self) -> Scale {
        let (least, most, step, customary, measure) = match self {
            Self::MinimumWage => (0, 40, 1, 0, Measure::WagePerMinute),
            Self::WorkdayLimit => (360, MAXIMUM_WORKDAY, 30, MAXIMUM_WORKDAY, Measure::Workday),
            Self::ChildLabor => (8, 18, 1, ADOLESCENCE_YEARS, Measure::Years),
            Self::LaborProtection => (0, 900, 50, 0, Measure::PerMille),
            Self::UnionProtection => (0, 1000, 50, 0, Measure::PerMille),
            Self::IncomeTax | Self::CorporateTax => (0, 500, 10, 0, Measure::PerMille),
            Self::PoorRate => (0, 1000, 50, 0, Measure::PerMille),
            Self::PoorRelief => (0, 28, 1, 0, Measure::Days),
            Self::IncomeFloor | Self::Pensions => (0, 2000, 50, 0, Measure::PerHead),
            Self::UnemploymentBenefit => (0, 6000, 100, 0, Measure::PerHead),
            Self::Healthcare => (0, 1000, 50, 0, Measure::PerMille),
        };
        Scale {
            least,
            most,
            step,
            customary,
            measure,
        }
    }

    pub const fn chapter(self) -> Chapter {
        match self {
            Self::MinimumWage
            | Self::WorkdayLimit
            | Self::ChildLabor
            | Self::LaborProtection
            | Self::UnionProtection => Chapter::Labor,
            Self::IncomeTax | Self::CorporateTax | Self::PoorRate => Chapter::Revenue,
            Self::PoorRelief
            | Self::IncomeFloor
            | Self::Pensions
            | Self::UnemploymentBenefit
            | Self::Healthcare => Chapter::Welfare,
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::MinimumWage => "Minimum wage",
            Self::WorkdayLimit => "Working day limit",
            Self::ChildLabor => "Minimum working age",
            Self::LaborProtection => "Labour protection",
            Self::UnionProtection => "Union protection",
            Self::IncomeTax => "Income tax",
            Self::CorporateTax => "Corporate tax",
            Self::PoorRate => "Poor rate",
            Self::PoorRelief => "Poor relief",
            Self::IncomeFloor => "Income floor",
            Self::Pensions => "Old-age pension",
            Self::UnemploymentBenefit => "Unemployment benefit",
            Self::Healthcare => "Healthcare",
        }
    }

    pub const fn summary(self) -> &'static str {
        match self {
            Self::MinimumWage => "Firms may not post a wage below this rate per minute worked.",
            Self::WorkdayLimit => {
                "Longest day an employer may ask of one person, 14 hours at most; the next shift takes over unfinished work while the business is open."
            }
            Self::ChildLabor => {
                "Children younger than this may not take paid work or count as workers."
            }
            Self::LaborProtection => {
                "Safety standard firms must meet with guards and equipment; it cuts workplace deaths. It also makes the police pursue owners who have union members killed."
            }
            Self::UnionProtection => {
                "Legal protection for trade unions: it stops wage cuts, claims a share of spare profit and shields members from dismissal."
            }
            Self::IncomeTax => "Share of each day's wages paid into the public funds.",
            Self::CorporateTax => "Share of each firm's daily profit paid into the public funds.",
            Self::PoorRate => {
                "Most a firm can be rated in a day, as a share of its spare cash, to meet unfunded claims."
            }
            Self::PoorRelief => {
                "Days of bread, and fuel in frost, guaranteed to landless households short of both."
            }
            Self::IncomeFloor => "Daily income per head every household is topped up to.",
            Self::Pensions => "Daily pension paid for each member past retirement age.",
            Self::UnemploymentBenefit => "Daily benefit paid for each worker without a job.",
            Self::Healthcare => {
                "Share of the population under public medical officers, hired from the workforce; their care cuts deaths from illness."
            }
        }
    }
}

impl Chapter {
    pub const fn title(self) -> &'static str {
        match self {
            Self::Labor => "Labour",
            Self::Revenue => "Revenue",
            Self::Welfare => "Welfare",
        }
    }

    pub fn statutes(self) -> impl Iterator<Item = Statute> {
        Statute::ALL
            .into_iter()
            .filter(move |statute| statute.chapter() == self)
    }
}

impl Measure {
    pub fn reading(self, value: u32) -> String {
        match self {
            Self::WagePerMinute => format!("{value} per minute"),
            Self::Workday => match (value / 60, value % 60) {
                (hours, 0) => format!("{hours} hours"),
                (hours, minutes) => format!("{hours} hours {minutes} minutes"),
            },
            Self::Years => format!("{value} years"),
            Self::PerMille => format!("{}.{}%", value / 10, value % 10),
            Self::Days => format!("{value} days"),
            Self::PerHead => format!("{value} a head daily"),
        }
    }
}

impl Scale {
    pub const fn admits(self, value: u32) -> bool {
        value >= self.least && value <= self.most
    }
}

impl Default for Legislation {
    fn default() -> Self {
        Self {
            settings: Statute::ALL.map(|statute| statute.scale().customary),
        }
    }
}

impl Legislation {
    pub fn poor_law() -> Self {
        Self::default()
            .enacting(Statute::PoorRelief, 7)
            .enacting(Statute::PoorRate, SETTING_SCALE)
    }

    const fn enacting(self, statute: Statute, value: u32) -> Self {
        let mut settings = self.settings;
        settings[statute.index()] = value;
        Self { settings }
    }

    pub fn enact(self, statute: Statute, value: u32) -> Result<Self> {
        let scale = statute.scale();
        scale
            .admits(value)
            .then_some(self.enacting(statute, value))
            .with_context(|| {
                format!(
                    "{} must lie between {} and {}, not {value}",
                    statute.title(),
                    scale.least,
                    scale.most
                )
            })
    }

    pub const fn setting(&self, statute: Statute) -> u32 {
        self.settings[statute.index()]
    }

    pub const fn workday(&self) -> u32 {
        self.setting(Statute::WorkdayLimit)
    }

    pub const fn settings(&self) -> [u32; Statute::COUNT] {
        self.settings
    }

    pub fn is_customary(&self) -> bool {
        *self == Self::default()
    }

    pub fn amends(&self, chapter: Chapter) -> bool {
        self.amendments()
            .any(|(statute, _)| statute.chapter() == chapter)
    }

    pub fn amendments(&self) -> impl Iterator<Item = (Statute, u32)> + '_ {
        Statute::ALL
            .into_iter()
            .map(|statute| (statute, self.setting(statute)))
            .filter(|&(statute, value)| value != statute.scale().customary)
    }
}

impl Amendment {
    pub fn new(statute: Statute, setting: u32) -> Result<Self> {
        Legislation::default()
            .enact(statute, setting)
            .map(|_| Self { statute, setting })
    }

    pub fn parse(text: &str) -> Result<Self> {
        let (name, setting) = text
            .split_once('=')
            .context("write a statute as name=setting, for example income_tax=120")?;
        let statute = serde_json::from_value(serde_json::Value::from(name.trim()))
            .with_context(|| format!("no statute is called {}", name.trim()))?;
        Self::new(statute, setting.trim().parse()?)
    }

    pub fn amend(amendments: &[Self], law: Legislation) -> Legislation {
        amendments.iter().fold(law, |law, amendment| {
            law.enacting(amendment.statute, amendment.setting)
        })
    }
}

impl TryFrom<BTreeMap<Statute, u32>> for Legislation {
    type Error = anyhow::Error;

    fn try_from(settings: BTreeMap<Statute, u32>) -> Result<Self> {
        settings
            .into_iter()
            .try_fold(Self::default(), |law, (statute, value)| {
                law.enact(statute, value)
            })
    }
}

impl From<Legislation> for BTreeMap<Statute, u32> {
    fn from(law: Legislation) -> Self {
        law.amendments().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn amendments_parse_names_and_settings_within_their_scales() {
        let amendment = Amendment::parse("income_tax = 120").unwrap();
        assert_eq!(amendment, Amendment::new(Statute::IncomeTax, 120).unwrap());
        assert_eq!(
            Amendment::amend(&[amendment], Legislation::default()).setting(Statute::IncomeTax),
            120
        );
        assert!(Amendment::parse("income_tax=900").is_err());
        assert!(Amendment::parse("tariff=10").is_err());
        assert!(Amendment::parse("income_tax").is_err());
    }

    #[test]
    fn no_law_allows_more_than_fourteen_hours() {
        let law = Legislation::default();
        assert_eq!(law.workday(), MAXIMUM_WORKDAY);
        assert_eq!(
            law.enact(Statute::WorkdayLimit, 510).unwrap().workday(),
            510
        );
        let measure = Statute::WorkdayLimit.scale().measure;
        assert_eq!(measure.reading(MAXIMUM_WORKDAY), "14 hours");
        assert!(law.enact(Statute::WorkdayLimit, 870).is_err());
        assert_eq!(measure.reading(480), "8 hours");
        assert_eq!(measure.reading(510), "8 hours 30 minutes");
        assert!(law.enact(Statute::WorkdayLimit, 330).is_err());
    }

    #[test]
    fn customary_law_serializes_as_an_empty_map() {
        let law = Legislation::default();
        assert_eq!(serde_json::to_value(law).unwrap(), json!({}));
        assert!(law.is_customary());
        assert_eq!(
            serde_json::from_value::<Legislation>(json!({})).unwrap(),
            law
        );
    }

    #[test]
    fn amendments_round_trip_and_stay_within_their_scales() {
        let law = Legislation::default()
            .enact(Statute::IncomeTax, 120)
            .unwrap()
            .enact(Statute::ChildLabor, 10)
            .unwrap();
        let document = serde_json::to_value(law).unwrap();
        assert_eq!(document, json!({"child_labor": 10, "income_tax": 120}));
        assert_eq!(
            serde_json::from_value::<Legislation>(document).unwrap(),
            law
        );
        assert!(
            Legislation::default()
                .enact(Statute::IncomeTax, 501)
                .is_err()
        );
        assert!(
            Legislation::default()
                .enact(Statute::ChildLabor, 7)
                .is_err()
        );
        assert!(serde_json::from_value::<Legislation>(json!({"tariff": 10})).is_err());
        assert!(serde_json::from_value::<Legislation>(json!({"poor_relief": 29})).is_err());
    }

    #[test]
    fn every_statute_admits_its_customary_setting_and_belongs_to_one_chapter() {
        for statute in Statute::ALL {
            let scale = statute.scale();
            assert!(scale.admits(scale.customary), "{statute:?}");
            assert!(scale.step > 0 && scale.step <= scale.most - scale.least);
            assert_eq!(
                Chapter::ALL
                    .into_iter()
                    .filter(|chapter| chapter.statutes().any(|entry| entry == statute))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn older_scenarios_carry_their_poor_law_and_working_age_into_legislation() {
        let config = crate::Scenario::baseline(3, 42, crate::Experiment::Baseline)
            .unwrap()
            .config()
            .clone();
        let mut document = serde_json::to_value(&config).unwrap();
        document["version"] = json!(8);
        document["poor_law"] = json!({"relief_days": 5});
        document["demography"]["minimum_work_age_years"] = json!(12);
        let migrated = serde_json::from_value::<crate::ScenarioConfig>(document).unwrap();
        assert_eq!(migrated.legislation.setting(Statute::PoorRelief), 5);
        assert_eq!(
            migrated.legislation.setting(Statute::PoorRate),
            SETTING_SCALE
        );
        assert_eq!(migrated.legislation.setting(Statute::ChildLabor), 12);
        let mut current = serde_json::to_value(&config).unwrap();
        current["poor_law"] = json!({"relief_days": 5});
        assert!(serde_json::from_value::<crate::ScenarioConfig>(current).is_err());
    }

    #[test]
    fn the_poor_law_relieves_a_week_and_rates_spare_cash_in_full() {
        let law = Legislation::poor_law();
        assert_eq!(law.setting(Statute::PoorRelief), 7);
        assert_eq!(law.setting(Statute::PoorRate), SETTING_SCALE);
        assert_eq!(law.amendments().count(), 2);
    }
}
