use super::{
    Dashboard, DashboardPage, cabinet, changed,
    theme::Tone,
    ui::{self, UiAction, WorkspaceSection},
};
use bad_econ_domain::{Chapter, ObservationSnapshot, Statute, enumerated};
use bevy::{
    picking::Pickable,
    prelude::*,
    ui_widgets::{
        Slider, SliderPrecision, SliderRange, SliderStep, SliderThumb, SliderValue, TrackClick,
        ValueChange,
    },
};

const THUMB: f32 = 14.0;

pub(super) struct ParliamentPlugin;

impl Plugin for ParliamentPlugin {
    fn build(&self, app: &mut App) {
        app.add_observer(amend).add_systems(
            Update,
            (
                settle.run_if(changed(|dashboard| dashboard.bill)),
                account.run_if(on_parliament),
            )
                .after(super::controls),
        );
    }
}

#[derive(Component, Clone, Copy)]
pub(super) struct Clause(pub Statute);

#[derive(Component, Clone, Copy)]
enum Gauge {
    Thumb(Statute),
    Fill(Statute),
}

#[derive(Component, Clone, Copy)]
struct Setting(Statute);

enumerated! {
    #[derive(Component, Clone, Copy)]
    enum Account {
        Funds,
        Revenue,
        Benefits,
        Salaries,
        Officers,
    }
}

impl Account {
    fn label(self) -> &'static str {
        match self {
            Self::Funds => "Public funds",
            Self::Revenue => "Taxes and rates, last day",
            Self::Benefits => "Benefits paid, last day",
            Self::Salaries => "Officers' pay, last day",
            Self::Officers => "Medical officers",
        }
    }

    fn value(self, current: &ObservationSnapshot, previous: &ObservationSnapshot) -> u64 {
        match self {
            Self::Funds => current.public_funds,
            Self::Revenue => current
                .public_revenue
                .saturating_sub(previous.public_revenue),
            Self::Benefits => current
                .public_benefits
                .saturating_sub(previous.public_benefits),
            Self::Salaries => current.public_wages.saturating_sub(previous.public_wages),
            Self::Officers => current.economy.medical_officers,
        }
    }
}

pub(super) fn panel(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(ui::workspace_panel(WorkspaceSection::Parliament))
        .with_children(|panel| {
            cabinet::masthead(panel, |title| {
                title.spawn(ui::heading("Parliament", 36.0, Tone::OnPrimary));
                title.spawn(ui::text(
                    "Each statute is a sliding scale. Changes take effect at the next day and are kept in checkpoints.",
                    13.0,
                    Tone::OnPrimary,
                ));
            });
            panel.spawn(ui::row(4.0)).with_children(|controls| {
                ui::button(controls, UiAction::RestoreLaw, "Restore launch law");
            });
            treasury(panel);
            Chapter::ALL
                .into_iter()
                .for_each(|chapter| chapter_card(panel, chapter));
        });
}

fn treasury(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((ui::card(8.0), Tone::Panel.surface(), Tone::Rule.outline()))
        .with_children(|card| {
            card.spawn(ui::heading("Treasury", 20.0, Tone::Accent));
            card.spawn(ui::text(
                "Income tax, corporate tax and the poor rate fill one public fund. It pays the medical officers first; the other welfare programmes share the rest and are cut pro rata when it runs short.",
                12.0,
                Tone::Muted,
            ));
            card.spawn(Node {
                justify_content: JustifyContent::SpaceBetween,
                ..ui::row(12.0)
            })
            .with_children(|figures| {
                Account::ALL.into_iter().for_each(|entry| {
                    figures.spawn(ui::column(2.0)).with_children(|figure| {
                        figure.spawn(ui::text(entry.label(), 12.0, Tone::Muted));
                        figure.spawn((entry, ui::heading("0", 18.0, Tone::Text)));
                    });
                });
            });
        });
}

fn chapter_card(parent: &mut ChildSpawnerCommands, chapter: Chapter) {
    parent
        .spawn((ui::card(14.0), Tone::Panel.surface(), Tone::Rule.outline()))
        .with_children(|card| {
            card.spawn(ui::heading(chapter.title(), 20.0, Tone::Accent));
            chapter.statutes().for_each(|statute| clause(card, statute));
        });
}

fn clause(parent: &mut ChildSpawnerCommands, statute: Statute) {
    let scale = statute.scale();
    parent.spawn(ui::column(5.0)).with_children(|row| {
        row.spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            ..ui::row(8.0)
        })
        .with_children(|head| {
            head.spawn(ui::heading(statute.title(), 15.0, Tone::Text));
            head.spawn((Setting(statute), ui::text("", 13.0, Tone::Accent)));
        });
        row.spawn((
            Slider {
                track_click: TrackClick::Snap,
                ..default()
            },
            Clause(statute),
            SliderValue(scale.customary as f32),
            SliderRange::new(scale.least as f32, scale.most as f32),
            SliderStep(scale.step as f32),
            SliderPrecision(0),
            Node {
                width: percent(100),
                height: px(20),
                flex_shrink: 0.0,
                ..default()
            },
        ))
        .with_children(|slider| {
            slider.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: px(0),
                    right: px(0),
                    top: px(8),
                    height: px(4),
                    border_radius: BorderRadius::all(px(2)),
                    ..default()
                },
                Tone::Rule.surface(),
                Pickable::IGNORE,
            ));
            slider
                .spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        left: px(0),
                        right: px(THUMB),
                        top: px(0),
                        bottom: px(0),
                        ..default()
                    },
                    Pickable::IGNORE,
                ))
                .with_children(|lane| {
                    lane.spawn((
                        Gauge::Fill(statute),
                        Node {
                            position_type: PositionType::Absolute,
                            left: px(0),
                            top: px(8),
                            height: px(4),
                            width: percent(0),
                            border_radius: BorderRadius::all(px(2)),
                            ..default()
                        },
                        Tone::Accent.surface(),
                        Pickable::IGNORE,
                    ));
                    lane.spawn((
                        Gauge::Thumb(statute),
                        SliderThumb,
                        Node {
                            position_type: PositionType::Absolute,
                            left: percent(0),
                            top: px(3),
                            width: px(THUMB),
                            height: px(14),
                            border: UiRect::all(px(1)),
                            border_radius: BorderRadius::MAX,
                            ..default()
                        },
                        Tone::Primary.surface(),
                        Tone::Brass.outline(),
                    ));
                });
        });
        row.spawn(ui::text(statute.summary(), 12.0, Tone::Muted));
    });
}

fn amend(
    event: On<ValueChange<f32>>,
    clauses: Query<&Clause>,
    mut actions: MessageWriter<UiAction>,
) {
    if let Ok(&Clause(statute)) = clauses.get(event.source) {
        let scale = statute.scale();
        let steps = ((event.value - scale.least as f32) / scale.step as f32)
            .round()
            .max(0.0) as u32;
        actions.write(UiAction::Amend(
            statute,
            (scale.least + steps * scale.step).min(scale.most),
        ));
    }
}

fn on_parliament(dashboard: Res<Dashboard>) -> bool {
    dashboard.page == DashboardPage::Parliament
}

fn fraction(statute: Statute, setting: u32) -> f32 {
    let scale = statute.scale();
    (setting - scale.least) as f32 / (scale.most - scale.least) as f32
}

fn settle(
    dashboard: Res<Dashboard>,
    clauses: Query<(Entity, &Clause)>,
    mut gauges: Query<(&Gauge, &mut Node)>,
    mut settings: Query<(&Setting, &mut Text)>,
    mut commands: Commands,
) {
    let bill = dashboard.bill;
    clauses.iter().for_each(|(entity, &Clause(statute))| {
        commands
            .entity(entity)
            .insert(SliderValue(bill.setting(statute) as f32));
    });
    let extent = |statute| percent(100.0 * fraction(statute, bill.setting(statute)));
    gauges
        .iter_mut()
        .for_each(|(&gauge, mut node)| match gauge {
            Gauge::Thumb(statute) => node.left = extent(statute),
            Gauge::Fill(statute) => node.width = extent(statute),
        });
    settings
        .iter_mut()
        .for_each(|(&Setting(statute), mut text)| {
            text.0 = statute.scale().measure.reading(bill.setting(statute));
        });
}

fn account(dashboard: Res<Dashboard>, mut figures: Query<(&Account, &mut Text)>) {
    let display = dashboard.data.lock();
    let latest = &display.snapshot;
    let prior = display.history.iter().rev().nth(1).unwrap_or(latest);
    figures.iter_mut().for_each(|(entry, mut text)| {
        text.set_if_neq(Text(grouped(entry.value(latest, prior))));
    });
}

fn grouped(value: u64) -> String {
    let digits = value.to_string();
    digits
        .chars()
        .rev()
        .collect::<Vec<_>>()
        .chunks(3)
        .map(|chunk| chunk.iter().rev().collect::<String>())
        .rev()
        .collect::<Vec<_>>()
        .join(",")
}
