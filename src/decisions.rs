use anyhow::{Context, Result, anyhow};
use bad_econ_compute::Device;
use bad_econ_domain::{
    ActorKind, ColumnIndex, Detail, Economy, Experiment, Field, Good, GroupTarget, Scenario,
    StateColumn, enterprise::ExpansionPolicy, labor::UnionStanding,
};
use bad_econ_simulation::Simulation;
use std::{
    fmt::{self, Display, Formatter},
    fs,
    io::{BufWriter, Write},
    ops::Range,
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
};

const SNAPSHOT_DAYS: u32 = 5;
const DISTRICTS: u32 = 4;
const SETUP: &str = include_str!("decisions.sql");

const BOUGHT: [Good; 8] = [
    Good::Bread,
    Good::Clothes,
    Good::Furniture,
    Good::Glass,
    Good::Linen,
    Good::Cloth,
    Good::LuxuryClothes,
    Good::LuxuryFurniture,
];

const DEATHS: [Field; 5] = [
    Field::BackgroundDeaths,
    Field::OccupationalDeaths,
    Field::FamineDeaths,
    Field::ColdDeaths,
    Field::ViolentDeaths,
];

const PEOPLE: [(&str, Field); 27] = [
    ("infant", Field::Infants),
    ("child", Field::Children),
    ("young_adult", Field::YoungAdults),
    ("older_adult", Field::OlderAdults),
    ("senior", Field::Seniors),
    ("fertile_woman", Field::FemaleYoungAdults),
    ("new_mother", Field::RecoveringMothers),
    ("farmland", Field::LandPlots),
    ("cash", Field::Cash),
    ("income", Field::IncomeForecast),
    ("bread", Field::Bread),
    ("bread_price", Field::FoodPrice),
    ("employer", Field::Job),
    ("contract_days", Field::JobDaysRemaining),
    ("worked", Field::Employed),
    ("union_member", Field::UnionMembers),
    ("union_standing", Field::UnionStanding),
    ("owns_firm", Field::InvestmentFirm),
    ("housed", Field::HousingAvailable),
    ("rent_debt", Field::RentArrears),
    ("landlord", Field::Landlord),
    ("bread_shop", Field::BreadShop),
    ("hunger", Field::CohortFamineExposure),
    ("fatigue", Field::Fatigue),
    ("grievance", Field::Grievance),
    ("clothes", Field::Clothes),
    ("furniture", Field::Furniture),
];

const FIRMS: [(&str, Field); 21] = [
    ("status", Field::EnterpriseStatus),
    ("staff", Field::Workforce),
    ("planned_staff", Field::Plan),
    ("open_jobs", Field::Slots),
    ("cash", Field::Cash),
    ("costs", Field::OperatingReserve),
    ("price", Field::Price),
    ("wage", Field::Wage),
    ("demand", Field::Demand),
    ("sold", Field::Sales),
    ("turned_away", Field::Unfilled),
    ("bought", Field::Purchased),
    ("produced", Field::Produced),
    ("revenue", Field::BusinessRevenue),
    ("planned_growth", Field::PendingCapacity),
    ("building_left", Field::ConstructionRemaining),
    ("union_members", Field::UnionMembers),
    ("strikers", Field::StruckMembers),
    ("union_tactic", Field::EmployerTactic),
    ("notoriety", Field::Notoriety),
    ("idle_days", Field::IdleDays),
];

const OTHERS: [Field; 9] = [
    Field::LivingMembers,
    Field::GrossIncome,
    Field::Shortage,
    Field::PoorRelief,
    Field::CartageIncome,
    Field::GrainSales,
    Field::GrainQuote,
    Field::CohortBirths,
    Field::EnterpriseModel,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Survey {
    pub people: u32,
    pub detail: Detail,
    pub days: u32,
    pub seeds: Vec<u64>,
    pub output: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subject {
    Everybody,
    Firms,
}

impl From<Detail> for Subject {
    fn from(detail: Detail) -> Self {
        match detail.people {
            GroupTarget::EACH => Self::Everybody,
            _ => Self::Firms,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Worked,
    Bought(Good),
    WentHungry,
    GotRelief,
    CartedGoods,
    SoldGrain,
    FoundJob,
    LostJob,
    ChangedEmployer,
    JoinedUnion,
    LeftUnion,
    WalkedOut,
    WentBackToWork,
    WasBlacklisted,
    LostHome,
    MovedHome,
    FellBehindOnRent,
    HadChild,
    Died(Field),
    TookFirm,
    GaveUpFirm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event {
    decision: Decision,
    amount: u64,
    partner: u64,
}

struct Night(Vec<Vec<u64>>);

struct Person<'a> {
    before: &'a Night,
    after: &'a Night,
    row: usize,
}

#[derive(Clone, Copy)]
enum Sheet {
    Homes,
    Firms,
    People,
    FirmDays,
    Decisions,
}

struct Page {
    duckdb: Child,
    lines: BufWriter<ChildStdin>,
}

struct Book {
    people: Page,
    firm_days: Page,
    decisions: Page,
}

impl Display for Decision {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Worked => f.write_str("worked"),
            Self::Bought(good) => write!(f, "bought {}", good.to_string().to_lowercase()),
            Self::WentHungry => f.write_str("went hungry"),
            Self::GotRelief => f.write_str("got relief"),
            Self::CartedGoods => f.write_str("carted goods"),
            Self::SoldGrain => f.write_str("sold grain"),
            Self::FoundJob => f.write_str("found a job"),
            Self::LostJob => f.write_str("lost a job"),
            Self::ChangedEmployer => f.write_str("changed employer"),
            Self::JoinedUnion => f.write_str("joined a union"),
            Self::LeftUnion => f.write_str("left a union"),
            Self::WalkedOut => f.write_str("walked out"),
            Self::WentBackToWork => f.write_str("went back to work"),
            Self::WasBlacklisted => f.write_str("was blacklisted"),
            Self::LostHome => f.write_str("lost home"),
            Self::MovedHome => f.write_str("moved home"),
            Self::FellBehindOnRent => f.write_str("fell behind on rent"),
            Self::HadChild => f.write_str("had a child"),
            Self::Died(Field::OccupationalDeaths) => f.write_str("died at work"),
            Self::Died(Field::FamineDeaths) => f.write_str("starved"),
            Self::Died(Field::ColdDeaths) => f.write_str("froze"),
            Self::Died(Field::ViolentDeaths) => f.write_str("was killed"),
            Self::Died(_) => f.write_str("died of age or illness"),
            Self::TookFirm => f.write_str("took on a firm"),
            Self::GaveUpFirm => f.write_str("gave up a firm"),
        }
    }
}

impl Decision {
    fn when(self, amount: u64, partner: u64) -> Option<Event> {
        (amount > 0).then_some(Event {
            decision: self,
            amount,
            partner,
        })
    }
}

impl Night {
    fn watched() -> Vec<ColumnIndex> {
        let named = PEOPLE.iter().chain(&FIRMS).map(|&(_, field)| field);
        let fields = named.chain(OTHERS).chain(DEATHS);
        let stocks = BOUGHT.map(Field::inventory);
        let used = BOUGHT.map(StateColumn::Consumption);
        let made = BOUGHT.map(StateColumn::HouseholdOutput);
        fields
            .chain(stocks)
            .map(ColumnIndex::from)
            .chain(used.into_iter().chain(made).map(ColumnIndex::from))
            .collect()
    }

    fn of(simulation: &Simulation) -> Result<Self> {
        Ok(Self::holding(
            Self::watched()
                .into_iter()
                .zip(simulation.columns(&Self::watched())?),
        ))
    }

    fn holding(columns: impl Iterator<Item = (ColumnIndex, Vec<u64>)>) -> Self {
        Self(columns.fold(Vec::new(), |mut held, (column, values)| {
            held.resize(held.len().max(column.get() + 1), Vec::new());
            held[column.get()] = values;
            held
        }))
    }

    fn value(&self, column: impl Into<ColumnIndex>, row: usize) -> u64 {
        self.0
            .get(column.into().get())
            .and_then(|values| values.get(row))
            .copied()
            .unwrap_or_default()
    }
}

impl Person<'_> {
    fn was(&self, column: impl Into<ColumnIndex>) -> u64 {
        self.before.value(column, self.row)
    }

    fn is(&self, column: impl Into<ColumnIndex>) -> u64 {
        self.after.value(column, self.row)
    }

    fn gained(&self, field: Field) -> u64 {
        self.is(field).saturating_sub(self.was(field))
    }

    fn lost(&self, field: Field) -> u64 {
        self.was(field).saturating_sub(self.is(field))
    }

    fn alive(&self) -> u64 {
        self.is(Field::LivingMembers).min(1)
    }

    fn turned(&self, standing: UnionStanding) -> u64 {
        let code = standing as u64;
        let field = Field::UnionStanding;
        (self.was(field) != code && self.is(field) == code).into()
    }

    fn purchase(&self, good: Good) -> Option<Event> {
        let [stock, used, made]: [ColumnIndex; 3] = [
            Field::inventory(good).into(),
            StateColumn::Consumption(good).into(),
            StateColumn::HouseholdOutput(good).into(),
        ];
        let had = self.was(stock) + self.was(used) + self.is(made);
        let has = self.is(stock) + self.is(used) + self.was(made);
        let shop = match good {
            Good::Bread => self.is(Field::BreadShop),
            _ => 0,
        };
        Decision::Bought(good).when(has.saturating_sub(had), shop)
    }

    fn job_change(&self) -> Option<Event> {
        match [self.was(Field::Job), self.is(Field::Job)] {
            [0, employer] => Decision::FoundJob.when(employer.min(1), employer),
            [employer, 0] => Decision::LostJob.when(1, employer),
            [before, after] => Decision::ChangedEmployer.when(u64::from(before != after), after),
        }
    }

    fn firm_change(&self) -> Option<Event> {
        match [
            self.was(Field::InvestmentFirm),
            self.is(Field::InvestmentFirm),
        ] {
            [before, 0] => Decision::GaveUpFirm.when(before.min(1), before),
            [before, after] => Decision::TookFirm.when(u64::from(before != after), after),
        }
    }

    fn move_home(&self) -> Option<Event> {
        let landlord = self.is(Field::Landlord);
        let moved = landlord > 0 && landlord != self.was(Field::Landlord);
        Decision::MovedHome.when(moved.into(), landlord)
    }

    fn strike(&self) -> [Option<Event>; 3] {
        let job = self.is(Field::Job);
        let struck = self.was(Field::UnionStanding) == UnionStanding::Striking as u64;
        [
            Decision::WalkedOut.when(self.turned(UnionStanding::Striking), job),
            Decision::WasBlacklisted.when(
                self.turned(UnionStanding::Blacklisted),
                self.was(Field::Job),
            ),
            Decision::WentBackToWork
                .when(self.turned(UnionStanding::Working) * u64::from(struck), job),
        ]
    }

    fn events(&self) -> impl Iterator<Item = Event> {
        let [job, last_job] = [self.is(Field::Job), self.was(Field::Job)];
        let landlord = self.was(Field::Landlord);
        let worked = self.is(Field::Employed).min(1) * self.gained(Field::GrossIncome).max(1);
        let grain = self.is(Field::GrainSales) * self.is(Field::GrainQuote);
        let homeless = self.lost(Field::HousingAvailable).min(1) * self.alive();
        let quit = self.lost(Field::UnionMembers).min(1) * self.alive();
        let daily = [
            Decision::Worked.when(worked, job),
            Decision::WentHungry.when(self.is(Field::Shortage), 0),
            Decision::GotRelief.when(self.gained(Field::PoorRelief), 0),
            Decision::CartedGoods.when(self.is(Field::CartageIncome), 0),
            Decision::SoldGrain.when(grain, 0),
            Decision::JoinedUnion.when(self.gained(Field::UnionMembers), job),
            Decision::LeftUnion.when(quit, last_job),
            Decision::LostHome.when(homeless, landlord),
            Decision::FellBehindOnRent.when(self.gained(Field::RentArrears), landlord),
            Decision::HadChild.when(self.gained(Field::CohortBirths), 0),
            self.job_change(),
            self.firm_change(),
            self.move_home(),
        ];
        let bought = BOUGHT.map(|good| self.purchase(good));
        let deaths = DEATHS.map(|cause| Decision::Died(cause).when(self.gained(cause), last_job));
        daily
            .into_iter()
            .chain(self.strike())
            .chain(bought)
            .chain(deaths)
            .flatten()
    }
}

impl Sheet {
    fn name(self) -> &'static str {
        match self {
            Self::Homes => "homes",
            Self::Firms => "firms",
            Self::People => "people",
            Self::FirmDays => "firm_days",
            Self::Decisions => "decisions",
        }
    }

    fn columns(self) -> Vec<&'static str> {
        let names = |fields: &[(&'static str, Field)]| {
            fields.iter().map(|&(name, _)| name).collect::<Vec<_>>()
        };
        match self {
            Self::Homes => vec!["person", "x", "y", "district"],
            Self::Firms => vec![
                "firm", "good", "model", "owner", "ambition", "x", "y", "district",
            ],
            Self::People => [vec!["day", "person"], names(&PEOPLE)].concat(),
            Self::FirmDays => [vec!["day", "firm", "firms", "capacity"], names(&FIRMS)].concat(),
            Self::Decisions => vec!["day", "person", "amount", "partner", "decision"],
        }
    }

    fn kind(column: &str) -> &'static str {
        match column {
            "decision" => "VARCHAR",
            _ => "BIGINT",
        }
    }

    fn open(self, folder: &Path, seed: u64) -> Result<Page> {
        let columns = self.columns();
        let columns = columns
            .iter()
            .map(|column| format!("'{column}': '{}'", Self::kind(column)))
            .collect::<Vec<_>>()
            .join(", ");
        let sheet = folder.join(format!("{}-{seed}.parquet", self.name()));
        let query = format!(
            "SET preserve_insertion_order = false; COPY (SELECT {seed}::BIGINT AS seed, * FROM \
             read_csv('/dev/stdin', header = false, auto_detect = false, columns = {{{columns}}})) \
             TO '{}' (FORMAT parquet, COMPRESSION zstd)",
            sheet.display()
        );
        let mut duckdb = duckdb()
            .args(["-c", &query])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .context("this command needs DuckDB, such as from `brew install duckdb`")?;
        let lines = duckdb.stdin.take().context("DuckDB takes no input")?;
        Ok(Page {
            duckdb,
            lines: BufWriter::with_capacity(1 << 20, lines),
        })
    }
}

fn duckdb() -> Command {
    Command::new("duckdb")
}

fn finished(status: std::process::ExitStatus) -> Result<()> {
    status
        .success()
        .then_some(())
        .ok_or_else(|| anyhow!("DuckDB stopped with {status}"))
}

impl Page {
    fn cells(&mut self, cells: impl IntoIterator<Item = u64>) -> Result<()> {
        cells
            .into_iter()
            .enumerate()
            .try_for_each(|(place, cell)| match place {
                0 => write!(self.lines, "{cell}"),
                _ => write!(self.lines, ",{cell}"),
            })?;
        Ok(())
    }

    fn line(&mut self, cells: impl IntoIterator<Item = u64>) -> Result<()> {
        self.cells(cells)?;
        Ok(writeln!(self.lines)?)
    }

    fn close(mut self) -> Result<()> {
        self.lines.flush()?;
        drop(self.lines);
        finished(self.duckdb.wait()?)
    }
}

impl Book {
    fn open(folder: &Path, seed: u64) -> Result<Self> {
        Ok(Self {
            people: Sheet::People.open(folder, seed)?,
            firm_days: Sheet::FirmDays.open(folder, seed)?,
            decisions: Sheet::Decisions.open(folder, seed)?,
        })
    }

    fn snapshot(&mut self, day: u32, night: &Night, people: Range<usize>) -> Result<()> {
        people
            .filter(|&row| night.value(Field::LivingMembers, row) > 0)
            .try_for_each(|row| {
                let state = PEOPLE.iter().map(|&(_, field)| night.value(field, row));
                self.people
                    .line([day.into(), row as u64].into_iter().chain(state))
            })
    }

    fn decide(&mut self, day: u32, person: &Person<'_>) -> Result<()> {
        person.events().try_for_each(|event| {
            let Event {
                decision,
                amount,
                partner,
            } = event;
            let cells = [day.into(), person.row as u64, amount, partner];
            self.decisions.cells(cells)?;
            Ok(writeln!(self.decisions.lines, ",{decision}")?)
        })
    }

    fn trade(&mut self, day: u32, night: &Night, simulation: &Simulation) -> Result<()> {
        let actors = simulation.actors();
        actors.firm_indices().try_for_each(|row| {
            let actor = actors.at(row);
            let firm = [
                day.into(),
                row as u64,
                actor.establishments.open.into(),
                actor.capacity.into(),
            ];
            let state = FIRMS.iter().map(|&(_, field)| night.value(field, row));
            self.firm_days.line(firm.into_iter().chain(state))
        })
    }

    fn close(self) -> Result<()> {
        self.people.close()?;
        self.firm_days.close()?;
        self.decisions.close()
    }
}

impl Survey {
    pub fn record(&self, device: &Device) -> Result<()> {
        let folder = self.output.with_extension("sheets");
        fs::create_dir_all(&folder)?;
        self.seeds.iter().try_for_each(|&seed| {
            eprintln!("recording seed {seed}");
            self.world(seed, device, &folder)
        })?;
        let opened = duckdb()
            .arg(fs::canonicalize(&folder)?.with_extension("duckdb.new"))
            .args(["-c", SETUP])
            .current_dir(&folder)
            .stdout(Stdio::null())
            .status()?;
        finished(opened)?;
        fs::rename(folder.with_extension("duckdb.new"), &self.output)?;
        Ok(fs::remove_dir_all(&folder)?)
    }

    fn world(&self, seed: u64, device: &Device, folder: &Path) -> Result<()> {
        let scenario = Scenario::for_people(
            self.people,
            self.detail,
            Economy::Industrial,
            seed,
            Experiment::Baseline,
        )?;
        let people = match Subject::from(self.detail) {
            Subject::Everybody => 0..scenario.population_rows(),
            Subject::Firms => 0..0,
        };
        let map = scenario.config().map_size;
        let mut simulation = Simulation::new(scenario, device.clone())?;
        let mut book = Book::open(folder, seed)?;
        let opening = Night::of(&simulation)?;
        book.snapshot(0, &opening, people.clone())?;
        let closing = (1..=self.days).try_fold(opening, |before, day| {
            simulation.advance()?;
            let after = Night::of(&simulation)?;
            people.clone().try_for_each(|row| {
                book.decide(
                    day,
                    &Person {
                        before: &before,
                        after: &after,
                        row,
                    },
                )
            })?;
            book.trade(day, &after, &simulation)?;
            match day.is_multiple_of(SNAPSHOT_DAYS) {
                true => book.snapshot(day, &after, people.clone())?,
                false => (),
            }
            anyhow::Ok(after)
        })?;
        book.close()?;
        Self::settle(folder, seed, map, &simulation, &closing)
    }

    fn settle(
        folder: &Path,
        seed: u64,
        map: u32,
        simulation: &Simulation,
        closing: &Night,
    ) -> Result<()> {
        let mut homes = Sheet::Homes.open(folder, seed)?;
        let mut firms = Sheet::Firms.open(folder, seed)?;
        let actors = simulation.actors();
        (0..actors.len()).try_for_each(|row| {
            let actor = actors.at(row);
            let zone = |along: u32| u64::from(along) * u64::from(DISTRICTS) / u64::from(map + 1);
            let [x, y] = [actor.position.x, actor.position.y];
            let place = [x.into(), y.into(), zone(y) * u64::from(DISTRICTS) + zone(x)];
            match actor.kind {
                ActorKind::Household => homes.line([row as u64].into_iter().chain(place)),
                ActorKind::Firm(good) => {
                    let owner = actor.owner.0;
                    let ambition = ExpansionPolicy::draw(seed, actors.at(owner).identity);
                    let model = closing.value(Field::EnterpriseModel, row);
                    let firm = [
                        row as u64,
                        good as u64,
                        model,
                        owner as u64,
                        ambition.into(),
                    ];
                    firms.line(firm.into_iter().chain(place))
                }
            }
        })?;
        homes.close()?;
        firms.close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn night(cells: &[(ColumnIndex, u64)]) -> Night {
        Night::holding(cells.iter().map(|&(column, value)| (column, vec![value])))
    }

    fn decided(before: &[(ColumnIndex, u64)], after: &[(ColumnIndex, u64)]) -> Vec<Event> {
        let [before, after] = [before, after].map(night);
        let person = Person {
            before: &before,
            after: &after,
            row: 0,
        };
        person.events().collect()
    }

    #[test]
    fn a_night_nothing_changes_records_no_decision() {
        let same = [(Field::Job.into(), 7), (Field::Bread.into(), 3)];
        assert_eq!(decided(&same, &same), []);
    }

    #[test]
    fn bread_eaten_counts_as_bought_and_bread_baked_at_home_does_not() {
        let used = StateColumn::Consumption(Good::Bread).into();
        let made = StateColumn::HouseholdOutput(Good::Bread).into();
        let shop = (Field::BreadShop.into(), 9);
        let before = [(Field::Bread.into(), 2), (used, 10), (made, 0)];
        let after = [(Field::Bread.into(), 5), (used, 12), (made, 1), shop];
        assert_eq!(
            decided(&before, &after),
            [Event {
                decision: Decision::Bought(Good::Bread),
                amount: 4,
                partner: 9,
            }]
        );
    }

    #[test]
    fn a_job_change_names_the_firm_it_concerns() {
        let job = |firm| [(Field::Job.into(), firm)];
        let change = |before, after| {
            decided(&job(before), &job(after))
                .into_iter()
                .map(|event| (event.decision, event.partner))
                .collect::<Vec<_>>()
        };
        assert_eq!(change(0, 4), [(Decision::FoundJob, 4)]);
        assert_eq!(change(4, 0), [(Decision::LostJob, 4)]);
        assert_eq!(change(4, 5), [(Decision::ChangedEmployer, 5)]);
    }
}
