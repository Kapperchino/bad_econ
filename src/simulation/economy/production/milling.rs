use crate::domain::{ProductionMethod, food::FlourMill};
use crate::simulation::economy::*;

#[cube]
pub(in crate::simulation::economy) fn historical(economy: &EconomyView<'_>, firm: u32) -> bool {
    comptime!(economy.ledger.config.historical_mills == Feature::Enabled)
        && economy.actors.kind(firm).produces(Good::Flour)
        && !pricing::merchant(&economy.ledger, firm)
}

#[cube]
fn wind_or_water_shifts(capacity: u32) -> u32 {
    select(
        capacity >= comptime!(FlourMill::LARGE_CAPACITY),
        comptime!(FlourMill::Watermill.weekly_shifts()),
        select(
            capacity >= comptime!(FlourMill::MEDIUM_CAPACITY),
            comptime!(FlourMill::TowerWindmill.weekly_shifts()),
            comptime!(FlourMill::TraditionalWindmill.weekly_shifts()),
        ),
    )
}

#[cube]
fn scheduled_shifts(weekday: u32, days: u32, weekly: u32) -> u32 {
    (weekday + days) * weekly / 7 - weekday * weekly / 7
}

#[cube]
fn weekday(economy: &EconomyView<'_>, firm: u32, day: u32) -> u32 {
    (day % 7 + economy.actors.x(firm) % 7) % 7
}

#[cube]
pub(in crate::simulation::economy) fn steam_eligible(economy: &EconomyView<'_>, firm: u32) -> bool {
    economy.actors.capacity(firm) >= comptime!(FlourMill::MEDIUM_CAPACITY)
        && economy.ledger.number(Field::MillSteamAccess, firm) > 0
}

#[cube]
pub(in crate::simulation::economy) fn select_method(
    economy: &mut EconomyView<'_>,
    firm: u32,
    day: u32,
) {
    let mut steam = false;
    if steam_eligible(&*economy, firm) {
        let ledger = &economy.ledger;
        let equipped = !equal(ledger.value(Field::Tools, firm), zero())
            || ledger.number(Field::InstalledCapital, firm) > 0;
        let start = weekday(&*economy, firm, day);
        let grain = ledger.value(Field::Grain, firm);
        let fuel = ledger.value(Field::Coal, firm);
        let wind_or_water = scheduled_shifts(
            start,
            1,
            wind_or_water_shifts(economy.actors.capacity(firm)),
        );
        let steam_shifts =
            scheduled_shifts(start, 1, comptime!(FlourMill::SteamMill.weekly_shifts()));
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
    ledger.set_number(Field::InputTicks, firm, output * 5 / 4);
    ledger.set_number(
        Field::SecondInput,
        firm,
        select(steam, good_word(Good::Coal), 0),
    );
}

#[cube]
pub(in crate::simulation::economy) fn shift_limit(
    economy: &EconomyView<'_>,
    firm: u32,
    day: u32,
) -> u32 {
    let capacity = economy.actors.geographic_capacity(firm);
    let mut limit = capacity;
    if historical(economy, firm) {
        let weekly = select(
            economy
                .ledger
                .code::<ProductionMethod>(firm)
                .is(ProductionMethod::SteamMilling),
            comptime!(FlourMill::SteamMill.weekly_shifts()),
            wind_or_water_shifts(capacity),
        );
        limit = min(
            capacity,
            scheduled_shifts(weekday(economy, firm, day), 1, weekly),
        );
    }
    limit
}

#[cube]
pub(in crate::simulation::economy) fn input_limit(
    economy: &EconomyView<'_>,
    firm: u32,
    good: u32,
    day: u32,
    days: u32,
) -> Ticks {
    let steam = economy
        .ledger
        .code::<ProductionMethod>(firm)
        .is(ProductionMethod::SteamMilling)
        || (good == good_word(Good::Coal) && steam_eligible(economy, firm));
    let weekly = select(
        steam,
        comptime!(FlourMill::SteamMill.weekly_shifts()),
        wind_or_water_shifts(economy.actors.capacity(firm)),
    );
    let input = select(
        steam,
        comptime!(FlourMill::SteamMill.grain_per_batch()),
        comptime!(FlourMill::TraditionalWindmill.grain_per_batch()),
    );
    ticks(
        scheduled_shifts(weekday(economy, firm, day), days, weekly) * input,
        0,
    )
}
