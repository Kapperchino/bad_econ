use crate::*;
use bad_econ_domain::{ProductionMethod, food::FlourMill};

#[cube]
pub fn historical(economy: &EconomyView<'_>, firm: u32) -> bool {
    comptime!(economy.ledger.config.mills == MillModel::Historical)
        && economy
            .profiles
            .at(Ref::new(firm))
            .kind()
            .produces(Good::Flour)
        && !crate::firms::merchant(&economy.ledger, firm)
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
fn installed_shifts(economy: &EconomyView<'_>, firm: u32) -> u32 {
    wind_or_water_shifts(crate::firms::unit_crew(&economy.ledger, firm))
}

#[cube]
fn weekly_shifts(economy: &EconomyView<'_>, firm: u32) -> u32 {
    select(
        economy
            .ledger
            .code::<ProductionMethod>(firm)
            .is(ProductionMethod::SteamMilling),
        comptime!(FlourMill::SteamMill.weekly_shifts()),
        installed_shifts(economy, firm),
    )
}

#[cube]
pub fn unit_output(economy: &EconomyView<'_>, firm: u32) -> u32 {
    ceildiv(
        weekly_shifts(economy, firm) * economy.ledger.number(Field::OutputTicks, firm),
        7,
    )
}

#[cube]
fn scheduled_shifts(weekday: u32, days: u32, weekly: u32) -> u32 {
    (weekday + days) * weekly / 7 - weekday * weekly / 7
}

#[cube]
fn weekday(economy: &EconomyView<'_>, firm: u32, day: u32) -> u32 {
    (day % 7 + economy.profiles.at(Ref::new(firm)).x() % 7) % 7
}

#[cube]
pub fn steam_eligible(economy: &EconomyView<'_>, firm: u32) -> bool {
    crate::firms::unit_crew(&economy.ledger, firm) >= comptime!(FlourMill::TowerWindmill.crew())
        && economy.ledger.number(Field::MillSteamAccess, firm) > 0
}

#[cube]
pub fn select_method(economy: &mut EconomyView<'_>, firm: u32, day: u32) {
    let mut steam = false;
    let steam_method = code_word::<ProductionMethod>(ProductionMethod::SteamMilling);
    let eligible = steam_eligible(&*economy, firm);
    economy
        .ledger
        .set_number(Field::PlantMethod, firm, select(eligible, steam_method, 0));
    if eligible {
        let equipped = crate::firms::fitted(&*economy, firm, steam_method);
        let ledger = &economy.ledger;
        let start = weekday(&*economy, firm, day);
        let grain = ledger.value(Field::Grain, firm);
        let fuel = ledger.value(Field::Coal, firm);
        let mills = crate::firms::installed_units(&*economy, firm);
        let wind_or_water = mills * scheduled_shifts(start, 1, installed_shifts(&*economy, firm));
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
    let ledger = &mut economy.ledger;
    let output = select(
        steam,
        comptime!(FlourMill::STEAM_BATCH_KG),
        comptime!(FlourMill::BASIC_BATCH_KG),
    );
    ledger.set_number(
        Field::ActiveMethod,
        firm,
        select(
            steam,
            code_word::<ProductionMethod>(ProductionMethod::SteamMilling),
            0,
        ),
    );
    let minutes = ledger.number(Field::BasicLaborMinutes, firm);
    ledger.set_number(Field::LaborMinutes, firm, minutes);
    ledger.set_number(Field::OutputTicks, firm, output);
    ledger.set_number(Field::FirstInputTicks, firm, output * 5 / 4);
    ledger.set_number(Field::SecondInputTicks, firm, output * 5 / 4);
    ledger.set_number(
        Field::SecondInput,
        firm,
        select(steam, good_word(Good::Coal), 0),
    );
}

#[cube]
fn scheduled_batches(economy: &EconomyView<'_>, firm: u32, day: u32) -> u32 {
    let scheduled = crate::firms::installed_units(economy, firm)
        * scheduled_shifts(weekday(economy, firm, day), 1, weekly_shifts(economy, firm));
    select(
        historical(economy, firm),
        scheduled / crate::firms::batch_crew(&economy.ledger, firm),
        u32::MAX,
    )
}

#[cube]
pub fn positions(economy: &EconomyView<'_>, firm: u32) -> u32 {
    select(
        historical(economy, firm),
        economy.profiles.at(Ref::new(firm)).geographic_capacity(),
        crate::firms::staffing(economy, firm),
    )
}

#[cube]
pub fn daily_batches(economy: &EconomyView<'_>, firm: u32, day: u32) -> u32 {
    let positions = positions(economy, firm);
    min(
        scheduled_batches(economy, firm, day),
        positions / crate::firms::batch_crew(&economy.ledger, firm),
    )
}

#[cube]
pub fn input_limit(economy: &EconomyView<'_>, firm: u32, good: u32, day: u32, days: u32) -> Ticks {
    let steam = economy
        .ledger
        .code::<ProductionMethod>(firm)
        .is(ProductionMethod::SteamMilling)
        || (good == good_word(Good::Coal) && steam_eligible(economy, firm));
    let weekly = select(
        steam,
        comptime!(FlourMill::SteamMill.weekly_shifts()),
        installed_shifts(economy, firm),
    );
    let input = select(
        steam,
        comptime!(FlourMill::SteamMill.grain_per_batch()),
        comptime!(FlourMill::TraditionalWindmill.grain_per_batch()),
    );
    times32(
        crate::firms::installed_units(economy, firm)
            * scheduled_shifts(weekday(economy, firm, day), days, weekly),
        input,
    )
}
