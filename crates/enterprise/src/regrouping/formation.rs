use super::*;
use bad_econ_core::{table, table::TableName, world::TableStore};
use bad_econ_world::{registry::HouseholdFormation, tables::Purse};

#[table]
pub struct Formation {
    parent: u32,
    household: u32,
}

pub fn form_wallets(world: &World, formations: &[HouseholdFormation]) {
    if !formations.is_empty() && world.tables.get(Purse::NAME).is_some() {
        let rows = TableStore::filled::<Formation, FormationMirror, _>(
            &world.device,
            formations,
            |rows, at, formation| {
                rows.set_parent(at, formation.parent as u32);
                rows.set_household(at, formation.household as u32);
            },
        );
        world.beside([rows]).play().run(divide_wallet);
    }
}

#[system(over = Formation)]
fn divide_wallet(
    formation: FormationRow,
    actors: Actors,
    wallets: Wallets,
    profiles: Profiles<Reading>,
    config: EconomyConfig,
    roster: Roster,
    clock: Clock,
    mut control: Control,
) {
    let mut parent = actors.claim(Unique::<Actor>::assume(Ref::new(formation.parent())));
    let mut household = actors.claim(Unique::<Actor>::assume(Ref::new(formation.household())));
    let residents = parent.living_members();
    let bread = each_good(good_word(Good::Bread));
    let coal = each_good(good_word(Good::Coal));
    let wood = each_good(good_word(Good::Wood));
    let total_cash = plus(parent.cash(), household.cash()).record(&mut control.words);
    let total_bread =
        plus(parent.inventory(bread), household.inventory(bread)).record(&mut control.words);
    let total_coal =
        plus(parent.inventory(coal), household.inventory(coal)).record(&mut control.words);
    let total_wood =
        plus(parent.inventory(wood), household.inventory(wood)).record(&mut control.words);
    parent.set_living_members(plus(residents, ticks(1, 0)).record(&mut control.words));
    parent.set_inventory(bread, total_bread);
    parent.set_inventory(coal, total_coal);
    parent.set_inventory(wood, total_wood);
    parent.set_cash(total_cash);
    wallets.observe(&parent.view(), jobs(&roster, &parent.view()));
    let reason = Code::<Leavers>::select(
        equal(household.investment_good(), zero()),
        Code::<Leavers>::of(Leavers::Anybody),
        Code::<Leavers>::of(Leavers::Wealthiest),
    );
    let lot = selection(&config, &clock, &profiles, formation.parent());
    let moved = wallets.transfer(&mut parent, &mut household, 1, reason, lot);
    #[comptime]
    if let ComptimeOption::Some(crews) = &roster.crews {
        let from = Ref::<Crew>::new(formation.parent());
        let to = Ref::<Crew>::new(formation.household());
        let mut leaving = crews.claim(Unique::<Crew>::assume(from));
        let mut joining = crews.claim(Unique::<Crew>::assume(to));
        let staff = seated_workers(&leaving.view());
        share_crews(&mut leaving, &mut joining, moved.working, staff);
        report_job(&mut parent, &leaving.view());
        report_job(&mut household, &joining.view());
        let members = minimum(
            parent.union_members(),
            ticks(union_members(&joining.view()), 0),
        );
        parent.set_union_members(minus(parent.union_members(), members));
        household.set_union_members(members);
    }
    parent.set_living_members(residents);
    parent.set_cash(minus(total_cash, narrowed(moved.cash)));
    parent.set_inventory(bread, minus(total_bread, narrowed(moved.bread)));
    parent.set_inventory(coal, minus(total_coal, narrowed(moved.coal)));
    parent.set_inventory(wood, minus(total_wood, narrowed(moved.wood)));
    parent.set_income_forecast(minus(parent.income_forecast(), narrowed(moved.income)));
    parent.set_rent_arrears(minus(parent.rent_arrears(), narrowed(moved.arrears)));
    household.set_cash(narrowed(moved.cash));
    household.set_inventory(bread, narrowed(moved.bread));
    household.set_inventory(coal, narrowed(moved.coal));
    household.set_inventory(wood, narrowed(moved.wood));
    household.set_income_forecast(narrowed(moved.income));
    household.set_rent_arrears(narrowed(moved.arrears));
}
