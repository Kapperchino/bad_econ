use crate::*;
use bad_econ_domain::{ProductionMethod, food::FlourMill};
use bad_econ_world::{
    business::{batch_crew, fitted, installed_units, merchant, staffing, unit_crew},
    stock::each_good,
    tables::{ActorRow, ActorView},
};

#[cube]
pub fn historical(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> bool {
    comptime!(config.mills == MillModel::Historical)
        && profiles
            .at(Ref::beside(firm.id()))
            .kind()
            .produces(Good::Flour)
        && !merchant(firm)
}

#[cube]
fn wind_or_water_shifts(crew: u32) -> u32 {
    select(
        crew >= comptime!(FlourMill::Watermill.crew()),
        comptime!(FlourMill::Watermill.weekly_shifts()),
        select(
            crew >= comptime!(FlourMill::TowerWindmill.crew()),
            comptime!(FlourMill::TowerWindmill.weekly_shifts()),
            comptime!(FlourMill::TraditionalWindmill.weekly_shifts()),
        ),
    )
}

#[cube]
fn installed_shifts(firm: &ActorView) -> u32 {
    wind_or_water_shifts(unit_crew(firm))
}

#[cube]
fn weekly_shifts(firm: &ActorView) -> u32 {
    select(
        firm.code::<ProductionMethod>()
            .is(ProductionMethod::SteamMilling),
        comptime!(FlourMill::SteamMill.weekly_shifts()),
        installed_shifts(firm),
    )
}

#[cube]
pub fn unit_output(firm: &ActorView) -> u32 {
    ceildiv(
        weekly_shifts(firm) * firm.output_ticks().extract(LOW_WORD),
        7,
    )
}

#[cube]
fn scheduled_shifts(weekday: u32, days: u32, weekly: u32) -> u32 {
    (weekday + days) * weekly / 7 - weekday * weekly / 7
}

#[cube]
fn weekday(profiles: &Profiles<Reading>, firm: &ActorView, day: u32) -> u32 {
    (day % 7 + profiles.at(Ref::beside(firm.id())).x() % 7) % 7
}

#[cube]
pub fn steam_eligible(firm: &ActorView) -> bool {
    unit_crew(firm) >= comptime!(FlourMill::TowerWindmill.crew())
        && firm.mill_steam_access().extract(LOW_WORD) > 0
}

#[cube]
pub fn select_method(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    day: u32,
) {
    let mut steam = false;
    let steam_method = code_word::<ProductionMethod>(ProductionMethod::SteamMilling);
    let eligible = steam_eligible(&firm.view());
    firm.set_plant_method(ticks(select(eligible, steam_method, 0), 0));
    if eligible {
        let mill = firm.view();
        let equipped = fitted(config, profiles, &mill, steam_method);
        let start = weekday(profiles, &mill, day);
        let grain = mill.inventory(each_good(good_word(Good::Grain)));
        let fuel = mill.inventory(each_good(good_word(Good::Coal)));
        let mills = installed_units(profiles, &mill);
        let wind_or_water = mills * scheduled_shifts(start, 1, installed_shifts(&mill));
        let steam_shifts =
            mills * scheduled_shifts(start, 1, comptime!(FlourMill::SteamMill.weekly_shifts()));
        let basic_batches = minimum(
            divide(
                grain,
                comptime!(FlourMill::TraditionalWindmill.grain_per_batch()),
            ),
            ticks(wind_or_water, 0),
        );
        let steam_batches = minimum(
            divide(
                minimum(grain, fuel),
                comptime!(FlourMill::SteamMill.grain_per_batch()),
            ),
            ticks(steam_shifts, 0),
        );
        steam = equipped
            && !equal(steam_batches, zero())
            && steam_batches.extract(LOW_WORD) * comptime!(FlourMill::STEAM_BATCH_KG)
                >= basic_batches.extract(LOW_WORD) * comptime!(FlourMill::BASIC_BATCH_KG);
    }
    let output = select(
        steam,
        comptime!(FlourMill::STEAM_BATCH_KG),
        comptime!(FlourMill::BASIC_BATCH_KG),
    );
    firm.set_active_method(ticks(
        select(
            steam,
            code_word::<ProductionMethod>(ProductionMethod::SteamMilling),
            0,
        ),
        0,
    ));
    let minutes = firm.basic_labor_minutes().extract(LOW_WORD);
    firm.set_labor_minutes(ticks(minutes, 0));
    firm.set_output_ticks(ticks(output, 0));
    firm.set_first_input_ticks(ticks(output * 5 / 4, 0));
    firm.set_second_input_ticks(ticks(output * 5 / 4, 0));
    firm.set_second_input(ticks(select(steam, good_word(Good::Coal), 0), 0));
}

#[cube]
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

#[cube]
pub fn positions(config: &EconomyConfig, profiles: &Profiles<Reading>, firm: &ActorView) -> u32 {
    select(
        historical(config, profiles, firm),
        profiles.at(Ref::beside(firm.id())).geographic_capacity(),
        staffing(profiles, firm),
    )
}

#[cube]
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

#[cube]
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
        comptime!(FlourMill::SteamMill.weekly_shifts()),
        installed_shifts(firm),
    );
    let input = select(
        steam,
        comptime!(FlourMill::SteamMill.grain_per_batch()),
        comptime!(FlourMill::TraditionalWindmill.grain_per_batch()),
    );
    times32(
        installed_units(profiles, firm)
            * scheduled_shifts(weekday(profiles, firm, day), days, weekly),
        input,
    )
}
