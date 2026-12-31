use crate::*;
use bad_econ_domain::{ProductionMethod, food::FlourMill};
use bad_econ_world::{
    business::{batch_crew, fitted, installed_units, merchant, staffing, unit_crew},
    stock::each_good,
    tables::{ActorRow, ActorView},
};

#[calculation]
pub fn historical(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    (const { config.mills == MillModel::Historical })
        && profiles
            .at(Ref::beside(firm.id()))
            .kind()
            .produces(Good::Flour)
        && !merchant(firm)
}

#[calculation]
fn installed_shifts(firm: &ActorView) -> u32 {
    let crew = unit_crew(firm);
    select(
        crew >= const { FlourMill::Watermill.crew() },
        const { FlourMill::Watermill.weekly_shifts() },
        select(
            crew >= const { FlourMill::TowerWindmill.crew() },
            const { FlourMill::TowerWindmill.weekly_shifts() },
            const { FlourMill::TraditionalWindmill.weekly_shifts() },
        ),
    )
}

#[calculation]
fn weekly_shifts(firm: &ActorView) -> u32 {
    select(
        firm.code::<ProductionMethod>()
            .is(ProductionMethod::SteamMilling),
        const { FlourMill::SteamMill.weekly_shifts() },
        installed_shifts(firm),
    )
}

#[calculation]
pub fn unit_output(firm: &ActorView) -> u32 {
    ceildiv(weekly_shifts(firm) * firm.output_ticks.extract(LOW_WORD), 7)
}

#[calculation]
fn scheduled_shifts(weekday: u32, days: u32, weekly: u32) -> u32 {
    (weekday + days) * weekly / 7 - weekday * weekly / 7
}

#[calculation]
fn weekday(profiles: &Profiles<Reading>, firm: &ActorView, day: u32) -> u32 {
    (day % 7 + profiles.at(Ref::beside(firm.id())).x() % 7) % 7
}

#[calculation]
pub fn steam_eligible(firm: &ActorView) -> bool {
    unit_crew(firm) >= (const { FlourMill::TowerWindmill.crew() })
        && firm.mill_steam_access.extract(LOW_WORD) > 0
}

#[calculation]
pub fn select_method(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    day: u32,
) {
    let mut steam = false;
    let steam_method = code_word::<ProductionMethod>(ProductionMethod::SteamMilling);
    let eligible = steam_eligible(&firm.view());
    firm.plant_method = ticks(select(eligible, steam_method, 0), 0);
    if eligible {
        let mill = firm.view();
        let equipped = fitted(config, profiles, &mill, steam_method);
        let start = weekday(profiles, &mill, day);
        let grain = mill.inventory(each_good(good_word(Good::Grain)));
        let fuel = mill.inventory(each_good(good_word(Good::Coal)));
        let mills = installed_units(profiles, &mill);
        let wind_or_water = mills * scheduled_shifts(start, 1, installed_shifts(&mill));
        let steam_shifts =
            mills * scheduled_shifts(start, 1, const { FlourMill::SteamMill.weekly_shifts() });
        let basic_batches = minimum(
            divide(
                grain,
                const { FlourMill::TraditionalWindmill.grain_per_batch() },
            ),
            ticks(wind_or_water, 0),
        );
        let steam_batches = minimum(
            divide(
                minimum(grain, fuel),
                const { FlourMill::SteamMill.grain_per_batch() },
            ),
            ticks(steam_shifts, 0),
        );
        steam = equipped
            && !equal(steam_batches, zero())
            && steam_batches.extract(LOW_WORD) * const { FlourMill::STEAM_BATCH_KG }
                >= basic_batches.extract(LOW_WORD) * const { FlourMill::BASIC_BATCH_KG };
    }
    let output = select(
        steam,
        const { FlourMill::STEAM_BATCH_KG },
        const { FlourMill::BASIC_BATCH_KG },
    );
    firm.active_method = ticks(select(steam, steam_method, 0), 0);
    let minutes = firm.basic_labor_minutes.extract(LOW_WORD);
    firm.labor_minutes = ticks(minutes, 0);
    firm.output_ticks = ticks(output, 0);
    firm.first_input_ticks = ticks(output * 5 / 4, 0);
    firm.second_input_ticks = ticks(output * 5 / 4, 0);
    firm.second_input = ticks(select(steam, good_word(Good::Coal), 0), 0);
}

#[calculation]
fn scheduled_batches(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    day: u32,
) -> u32 {
    let scheduled = installed_units(profiles, firm)
        * scheduled_shifts(weekday(profiles, firm, day), 1, weekly_shifts(firm));
    select(
        historical(config, profiles, firm),
        scheduled / batch_crew(firm),
        u32::MAX,
    )
}

#[calculation]
pub fn positions(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> u32 {
    select(
        historical(config, profiles, firm),
        profiles.at(Ref::beside(firm.id())).geographic_capacity(),
        staffing(profiles, firm),
    )
}

#[calculation]
pub fn daily_batches(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    day: u32,
) -> u32 {
    let positions = positions(config, profiles, firm);
    min(
        scheduled_batches(config, profiles, firm, day),
        positions / batch_crew(firm),
    )
}

#[calculation]
pub fn input_limit(
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    good: u32,
    day: u32,
    days: u32,
) -> Ticks {
    let steam = firm
        .code::<ProductionMethod>()
        .is(ProductionMethod::SteamMilling)
        || (good == good_word(Good::Coal) && steam_eligible(firm));
    let weekly = select(
        steam,
        const { FlourMill::SteamMill.weekly_shifts() },
        installed_shifts(firm),
    );
    let input = select(
        steam,
        const { FlourMill::SteamMill.grain_per_batch() },
        const { FlourMill::TraditionalWindmill.grain_per_batch() },
    );
    times32(
        installed_units(profiles, firm)
            * scheduled_shifts(weekday(profiles, firm, day), days, weekly),
        input,
    )
}
