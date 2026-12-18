mod atlas;
mod cabinet;
pub(crate) mod companies;
mod feedback;
mod graph;
mod model;
mod pacing;
mod parliament;
mod presentation;
mod railway;
mod theme;
mod ui;
mod verification;
mod worker;
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_domain::*;
use bad_econ_simulation::{
    Simulation,
    runtime::{RuntimeState, SimulationCommand},
};
use bevy::{
    input_focus::InputFocus,
    prelude::*,
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use crossbeam_channel::{Sender, unbounded};
use feedback::Cue;
use model::{Chart, ComparisonRun, DisplayState, Menu, Period, RunTarget, SeriesSelection};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use ui::{ActorSelection, UiAction};

#[derive(Resource)]
struct Launch {
    scenario: Scenario,
    workgroup: u32,
}
#[derive(Clone, Copy)]
pub enum ViewMode {
    Interactive,
    Verify,
}
#[derive(Resource)]
struct Dashboard {
    sender: Sender<Control>,
    data: SharedDisplay,
    selected: Identity,
    chart: Chart,
    page: DashboardPage,
    period: Period,
    series: SeriesSelection,
    bill: Legislation,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DashboardPage {
    #[default]
    Metrics,
    Chart,
    Companies(companies::CompanyPage),
    Parliament,
}

impl DashboardPage {
    fn company_page(self) -> Option<companies::CompanyPage> {
        match self {
            Self::Companies(page) => Some(page),
            _ => None,
        }
    }
}

struct Display {
    snapshot: ObservationSnapshot,
    history: VecDeque<ObservationSnapshot>,
    comparison: Option<ComparisonRun>,
    inspection: Option<Inspection>,
    firms: Vec<Actor>,
    companies: Vec<bad_econ_simulation::reporting::company_report::Business>,
    identities: Vec<Identity>,
    status: DisplayState,
    error: Option<String>,
    seed: u64,
    map_size: u32,
    speed: Speed,
    revisions: Revisions,
    cues: VecDeque<Cue>,
    legislation: Legislation,
}
impl Display {
    fn new(scenario: &Scenario) -> Self {
        Self {
            snapshot: ObservationSnapshot::default(),
            history: VecDeque::new(),
            comparison: None,
            inspection: None,
            firms: Vec::new(),
            companies: Vec::new(),
            identities: Vec::new(),
            status: DisplayState::Initializing,
            error: None,
            seed: scenario.config().seed,
            map_size: scenario.config().map_size,
            speed: Speed::Normal,
            revisions: Revisions::default(),
            cues: VecDeque::new(),
            legislation: scenario.config().legislation,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Revision(u64);

impl Revision {
    fn advance(&mut self) {
        self.0 = self.0.wrapping_add(1);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Revisions {
    display: Revision,
    observation: Revision,
    history: Revision,
    map: Revision,
}

#[derive(Clone)]
struct SharedDisplay(Arc<Mutex<Display>>);

impl SharedDisplay {
    fn new(scenario: &Scenario) -> Self {
        Self(Arc::new(Mutex::new(Display::new(scenario))))
    }

    fn lock(&self) -> MutexGuard<'_, Display> {
        self.0.lock().expect("dashboard lock")
    }

    fn publish(&self, update: impl FnOnce(&mut Display)) {
        let mut display = self.lock();
        update(&mut display);
        display.revisions.display.advance();
    }
}

#[derive(Default)]
struct Watch<T>(T);

impl<T: PartialEq> Watch<T> {
    fn changed(&mut self, current: T) -> bool {
        std::mem::replace(&mut self.0, current) != self.0
    }
}

fn reveal(node: Mut<Node>, display: bevy::ui::Display) {
    node.map_unchanged(|node| &mut node.display)
        .set_if_neq(display);
}

fn place(mut node: Mut<Node>, left: Val, top: Val) {
    if (node.left, node.top) != (left, top) {
        node.left = left;
        node.top = top;
    }
}

enum Control {
    Simulation(Box<SimulationCommand>),
    Inspect(InspectionRequest),
    Speed(Speed),
    Compare,
}
impl Control {
    fn command(command: SimulationCommand) -> Self {
        Self::Simulation(Box::new(command))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Speed {
    Slow,
    Normal,
    Fast,
}
impl Speed {
    fn period(self) -> Duration {
        match self {
            Self::Slow => Duration::from_secs(2),
            Self::Normal => Duration::from_millis(500),
            Self::Fast => Duration::ZERO,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Slow => "0.5 days/s",
            Self::Normal => "2 days/s",
            Self::Fast => "maximum",
        }
    }
}
enum WorkerState {
    Active,
    Stopped,
}
#[derive(Clone, Copy)]
enum Publication {
    Snapshot,
    Restart,
    Comparison { seed: u64, horizon: u64 },
}

pub fn run(scenario: Scenario, workgroup: u32, mode: ViewMode) -> Result<()> {
    let mut app = App::new();
    app.insert_resource(Launch {
        scenario,
        workgroup,
    })
    .insert_resource(ClearColor(theme::Theme::Light.color(theme::Tone::Canvas)))
    .add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Spatial Economy".into(),
            resolution: (1600, 960).into(),
            resize_constraints: bevy::window::WindowResizeConstraints {
                min_width: 1280.0,
                min_height: 800.0,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..Default::default()
    }))
    .add_plugins((
        theme::ThemePlugin,
        ui::UiPlugin,
        companies::CompaniesPlugin,
        presentation::PresentationPlugin,
        parliament::ParliamentPlugin,
        pacing::PacingPlugin,
        feedback::FeedbackPlugin,
    ))
    .add_systems(Startup, setup)
    .add_systems(Update, controls);
    if let ViewMode::Verify = mode {
        app.add_plugins(verification::VerificationPlugin);
    }
    match app.run() {
        AppExit::Success => Ok(()),
        AppExit::Error(code) => Err(anyhow::anyhow!("viewer exited with {code}")),
    }
}

fn setup(mut commands: Commands, launch: Res<Launch>, event_loop: Res<EventLoopProxyWrapper>) {
    commands.spawn((Camera2d, IsDefaultUiCamera));
    let data = SharedDisplay::new(&launch.scenario);
    let (sender, receiver) = unbounded();
    commands.insert_resource(Dashboard::new(
        sender,
        data.clone(),
        launch.scenario.identity(Row(0)).expect("first household"),
        Chart::Employment,
        launch.scenario.config().legislation,
    ));
    let scenario = launch.scenario.clone();
    let workgroup = launch.workgroup;
    let wake = (**event_loop).clone();
    std::thread::spawn(move || {
        let worker_wake = wake.clone();
        let result = Device::headless(workgroup)
            .and_then(|device| Simulation::new(scenario, device))
            .and_then(|simulation| {
                worker::run(simulation, receiver, data.clone(), move || {
                    let _ = worker_wake.send_event(WinitUserEvent::WakeUp);
                })
            });
        if let Err(error) = result {
            data.publish(|display| {
                display.status = DisplayState::Unavailable(error.to_string());
                display.cues.push_back(Cue::Error);
            });
            let _ = wake.send_event(WinitUserEvent::WakeUp);
        }
    });
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    focus: Option<Res<InputFocus>>,
    theme_switch: Query<(), With<ui::ThemeSwitch>>,
    launch: Res<Launch>,
    mut dashboard: ResMut<Dashboard>,
    mut actions: MessageReader<UiAction>,
) {
    let space = match focus
        .and_then(|focus| focus.get())
        .is_some_and(|entity| theme_switch.contains(entity))
    {
        true => SpaceKey::ThemeSwitch,
        false => SpaceKey::Run,
    };
    let sender = dashboard.sender.clone();
    actions
        .read()
        .copied()
        .chain(shortcuts(&keys, space))
        .filter_map(|action| dashboard.apply(action, &launch.scenario))
        .for_each(|control| {
            let _ = sender.send(control);
        });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpaceKey {
    Run,
    ThemeSwitch,
}

fn shortcuts(keys: &ButtonInput<KeyCode>, space: SpaceKey) -> Vec<UiAction> {
    let tab = match keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) {
        true => ActorSelection::Previous,
        false => ActorSelection::Next,
    };
    [
        (KeyCode::Space, UiAction::ToggleRun),
        (KeyCode::KeyN, UiAction::Step),
        (KeyCode::KeyR, UiAction::Reset),
        (KeyCode::KeyC, UiAction::Compare),
        (KeyCode::Digit1, UiAction::Speed(Speed::Slow)),
        (KeyCode::Digit2, UiAction::Speed(Speed::Normal)),
        (KeyCode::Digit3, UiAction::Speed(Speed::Fast)),
        (KeyCode::KeyH, UiAction::Inspect(ActorSelection::Household)),
        (KeyCode::KeyF, UiAction::Inspect(ActorSelection::Firm)),
        (KeyCode::Tab, UiAction::Inspect(tab)),
        (KeyCode::KeyG, UiAction::NextChart),
        (KeyCode::Escape, UiAction::Metrics),
    ]
    .into_iter()
    .filter(|&(key, _)| keys.just_pressed(key) && (key != KeyCode::Space || space == SpaceKey::Run))
    .map(|(_, action)| action)
    .collect()
}

impl Dashboard {
    fn new(
        sender: Sender<Control>,
        data: SharedDisplay,
        selected: Identity,
        chart: Chart,
        bill: Legislation,
    ) -> Self {
        Self {
            sender,
            data,
            selected,
            chart,
            page: DashboardPage::default(),
            period: Period::default(),
            series: SeriesSelection::default(),
            bill,
        }
    }

    fn menu(&self) -> Menu {
        self.chart.spec().menu
    }

    fn apply(&mut self, action: UiAction, scenario: &Scenario) -> Option<Control> {
        match action {
            UiAction::Companies => {
                self.page = DashboardPage::Companies(companies::CompanyPage::default());
                None
            }
            UiAction::Rank(order) => {
                self.page = DashboardPage::Companies(companies::CompanyPage::new(order));
                None
            }
            UiAction::CompanyPage(direction) => {
                let count = self.data.lock().companies.len();
                if let DashboardPage::Companies(page) = &mut self.page {
                    page.turn(direction, count);
                }
                None
            }
            UiAction::Menu(menu) => self.show(DashboardPage::Metrics, menu.charts()[0]),
            UiAction::Chart(chart) => self.show(DashboardPage::Chart, chart),
            UiAction::NextChart => self.show(DashboardPage::Chart, self.chart.next()),
            UiAction::Metrics => self.show(DashboardPage::Metrics, self.chart),
            UiAction::Period(period) => {
                self.period = period;
                None
            }
            UiAction::FocusSeries(index) => {
                self.series = self.series.toggled(index);
                None
            }
            UiAction::AllSeries => {
                self.series = SeriesSelection::All;
                None
            }
            UiAction::ToggleRun => Some(Control::command(match self.data.lock().status {
                DisplayState::Active(RuntimeState::Running) => SimulationCommand::Pause,
                _ => SimulationCommand::Resume,
            })),
            UiAction::Step => Some(Control::command(SimulationCommand::AdvanceDay)),
            UiAction::Reset => {
                self.bill = scenario.config().legislation;
                Some(Control::command(SimulationCommand::Reset(
                    scenario.clone().into(),
                )))
            }
            UiAction::Parliament => {
                self.page = DashboardPage::Parliament;
                None
            }
            UiAction::Amend(statute, setting) => self.amend(statute, setting),
            UiAction::RestoreLaw => self.propose(scenario.config().legislation),
            UiAction::Compare => Some(Control::Compare),
            UiAction::Speed(speed) => Some(Control::Speed(speed)),
            UiAction::Inspect(selection) => self.inspect(selection),
            UiAction::Atlas(_) | UiAction::ToggleDarkMode | UiAction::Sound | UiAction::Motion => {
                None
            }
        }
    }

    fn amend(&mut self, statute: Statute, setting: u32) -> Option<Control> {
        self.bill
            .enact(statute, setting)
            .ok()
            .and_then(|bill| self.propose(bill))
    }

    fn propose(&mut self, bill: Legislation) -> Option<Control> {
        (bill != self.bill || bill != self.data.lock().legislation).then(|| {
            self.bill = bill;
            Control::command(SimulationCommand::Enact(bill))
        })
    }

    fn show(&mut self, page: DashboardPage, chart: Chart) -> Option<Control> {
        self.page = page;
        self.chart = chart;
        self.series = SeriesSelection::All;
        None
    }

    fn inspect(&mut self, selection: ActorSelection) -> Option<Control> {
        let (identity, request) = {
            let display = self.data.lock();
            let identity = display.select(selection, self.selected);
            let request = identity
                .and_then(|identity| InspectionRequest::find(identity, &display.identities));
            (identity, request)
        };
        self.selected = identity.unwrap_or(self.selected);
        request.map(Control::Inspect)
    }
}

impl Display {
    fn select(&self, selection: ActorSelection, current: Identity) -> Option<Identity> {
        match selection {
            ActorSelection::Household => self.identities.first().copied(),
            ActorSelection::Firm => self.firms.first().map(|actor| actor.identity),
            ActorSelection::Identity(identity) => Some(identity),
            ActorSelection::Next => self.neighbour(current, 1),
            ActorSelection::Previous => self.neighbour(current, self.identities.len().max(1) - 1),
        }
    }

    fn neighbour(&self, current: Identity, step: usize) -> Option<Identity> {
        let index = self
            .identities
            .iter()
            .position(|&identity| identity == current)
            .unwrap_or(0);
        self.identities
            .get((index + step) % self.identities.len().max(1))
            .copied()
    }
}
