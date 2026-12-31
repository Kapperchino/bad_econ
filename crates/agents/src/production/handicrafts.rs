use crate::{households::home_production::SpareTime, *};
use bad_econ_core::Device;
use bad_econ_core::{table, world::TableStore};
use bad_econ_domain::{Scenario, handicrafts::Handicraft};
use bad_econ_world::{
    sidelines::{kept_back, practises_crafts},
    stock::{each_good, produce_at_home, use_input},
    tables::{ActorRow, ActorView, FirmRow},
};

#[table]
pub struct Craft {
    good: u32,
    minutes: u32,
    output: u32,
    material: u32,
    material_units: u32,
}

pub fn table(device: &Device, scenario: &Scenario) -> TableStore {
    TableStore::filled::<Craft, CraftMirror, _>(device, Handicraft::ALL, |crafts, row, craft| {
        let recipe = craft.recipe(scenario);
        crafts.set_good(row, craft.good() as u32);
        crafts.set_minutes(row, recipe.technique.labor_minutes);
        crafts.set_output(row, recipe.technique.output_ticks);
        crafts.set_material(row, craft.material().map_or(0, |good| good as u32));
        crafts.set_material_units(row, recipe.technique.input_ticks.first());
    })
}

#[calculation]
fn supplied(craft: &CraftView, farm: &ActorView) -> bool {
    let mut supplied = true;
    if craft.material > 0 {
        supplied = !lt(
            farm.inventory[each_good(craft.material())],
            ticks(craft.material_units, 0),
        );
    }
    supplied
}

#[calculation]
fn spend_material(craft: &CraftView, farm: &mut ActorRow) {
    if craft.material > 0 {
        use_input(farm, craft.material, ticks(craft.material_units, 0));
    }
}

#[calculation]
fn wanted(profiles: &Profiles<Reading>, craft: &CraftView, farm: &ActorView) -> bool {
    let kept = kept_back(profiles, farm, craft.good);
    let lot = plus(kept, ticks(craft.output, 0)).value;
    lt(farm.inventory[each_good(craft.good())], lot)
}

#[calculation]
pub fn practise(
    crafts: &Crafts,
    profiles: &Profiles<Reading>,
    farm: &mut ActorRow,
    farmer: &mut ActorRow,
) {
    if practises_crafts(profiles, &farm.view()) {
        let tools = const { Handicraft::Toolmaking as u32 };
        let toolmaking = crafts.at(Ref::<Craft>::new(tools));
        let first = select(supplied(&toolmaking, &farm.view()), tools, 0u32);
        for turn in 0..crafts.count() {
            let row = (first + turn) % crafts.count();
            let craft = crafts.at(Ref::<Craft>::new(row));
            let spare = SpareTime::of(&farmer.view());
            if spare.minutes() >= craft.minutes()
                && wanted(profiles, &craft, &farm.view())
                && supplied(&craft, &farm.view())
            {
                spend_material(&craft, farm);
                produce_at_home(farm, craft.good(), ticks(craft.output(), 0));
                spare.keep(farmer, spare.minutes() - craft.minutes());
            }
        }
    }
}

#[calculation]
pub fn open_quotes(
    tables: &MarketTables,
    profiles: &Profiles<Reading>,
    farm: &ActorView,
    retail: &mut FirmRow,
) {
    if practises_crafts(profiles, farm) {
        for good in const { [Good::Wood as u32, Good::Tools as u32] } {
            let at = each_good(good);
            let quote = retail.retail_quote[at];
            let opening = ticks(tables.opening_price(good - 1), 0);
            retail.retail_quote[at] = select(equal(quote, zero()), opening, quote);
        }
    }
}

#[calculation]
pub fn reprice(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    farm: &ActorView,
    retail: &mut FirmRow,
    day: u32,
) {
    let review = (day + profiles.at(Ref::beside(farm.id())).sequence())
        .is_multiple_of(const { Handicraft::DAYS_APART });
    if practises_crafts(profiles, farm) {
        for good in const { [Good::Wood as u32, Good::Tools as u32] } {
            let at = each_good(good);
            let quote = retail.retail_quote[at].extract(LOW_WORD);
            let sold = !equal(retail.retail_sold[at], zero());
            let left = lt(kept_back(profiles, farm, good), farm.inventory[at]);
            let step = max(ceildiv(quote * config.price_response, 20 * POLICY_SCALE), 1);
            let dearer = min(quote + step, const { PRICE_LIMIT });
            let cheaper = max(quote, step + config.minimum_price) - step;
            let next = select(
                sold && !left,
                dearer,
                select(review && left && !sold, cheaper, quote),
            );
            retail.retail_quote[at] = ticks(next, 0);
        }
    }
}
