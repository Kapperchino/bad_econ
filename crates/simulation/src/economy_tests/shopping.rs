use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_domain::{
    Detail, Economy, Experiment, Field, Good, GroupTarget, Scenario, State,
    enterprise::EnterpriseModel,
};

fn town() -> Result<Simulation> {
    let scenario = Scenario::for_people(
        5_000,
        Detail::from(GroupTarget::EACH),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario, device(64)?)?;
    (0..5).try_for_each(|_| simulation.advance())?;
    Ok(simulation)
}

fn households(state: &State) -> Vec<usize> {
    (0..state.actors.len())
        .filter(|&row| state.actors.kind(row).is_household())
        .filter(|&row| state.get(Field::LivingMembers, row) > 0)
        .collect()
}

fn shops(state: &State) -> Vec<usize> {
    state
        .actors
        .firm_indices()
        .filter(|&firm| {
            matches!(
                state.code::<EnterpriseModel>(firm),
                Ok(EnterpriseModel::Store | EnterpriseModel::Distributor)
            )
        })
        .collect()
}

fn total(state: &State, field: Field, rows: &[usize]) -> u64 {
    rows.iter().map(|&row| state.get(field, row)).sum()
}

fn share(state: &mut State, field: Field, rows: &[usize], amount: u64) {
    let each = amount / rows.len() as u64;
    let left = amount - each * rows.len() as u64;
    rows.iter().for_each(|&row| state.set(field, row, each));
    state.set(field, rows[0], each + left);
}

fn return_to_shops(state: &mut State, good: Good, kept: impl Fn(u64) -> u64) {
    let field = Field::inventory(good);
    let people = households(state);
    let shops = shops(state);
    let stock = total(state, field, &people) + total(state, field, &shops);
    people.iter().for_each(|&row| {
        let most = kept(state.get(Field::LivingMembers, row));
        state.set(field, row, state.get(field, row).min(most));
    });
    let left = stock - total(state, field, &people);
    share(state, field, &shops, left);
}

fn bought(simulation: &mut Simulation, state: &State, good: Good) -> Result<u64> {
    let field = Field::inventory(good);
    let before = total(state, field, &households(state));
    simulation.world.write_state(&state.values);
    simulation.advance()?;
    let after = simulation.download()?;
    Ok(total(&after, field, &households(&after)).saturating_sub(before))
}

#[test]
fn a_group_buys_what_its_members_lack_when_most_already_have_it_on_gpu() -> Result<()> {
    let mut grouped = town()?.compressed(GroupTarget::at_least_one(100))?;
    let mut state = grouped.download()?;
    return_to_shops(&mut state, Good::Linen, |people| people - people / 4);
    let bought = bought(&mut grouped, &state, Good::Linen)?;
    assert!(bought > 100, "{bought}");
    Ok(())
}

#[test]
fn wanting_a_dear_suit_leaves_people_money_for_cheap_glass_on_gpu() -> Result<()> {
    let mut alone = town()?;
    let mut state = alone.download()?;
    let people = households(&state);
    let cash = total(&state, Field::Cash, &people);
    share(&mut state, Field::Cash, &people, cash);
    return_to_shops(&mut state, Good::Glass, |_| 0);
    return_to_shops(&mut state, Good::LuxuryClothes, |_| 0);
    let bought = bought(&mut alone, &state, Good::Glass)?;
    assert!(bought > 100, "{bought}");
    Ok(())
}
