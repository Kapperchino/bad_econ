use bad_econ_compute::system;
use bad_econ_economy::phases::*;
use bad_econ_economy::prelude::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch};
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Experiment, Scenario};
    use bad_econ_world::tables::actor;

    #[derive(CubeType, CubeLaunch)]
    struct CloseInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        control: Box<[u32]>,
    }

    #[system(threads)]
    #[access(
        reads(
            Actor::active_method,
            Actor::batches_finished,
            Actor::cartage_income,
            Actor::cartage_minutes,
            Actor::enterprise_model,
            Actor::farm_hectares,
            Actor::first_input,
            Actor::food_need,
            Actor::gross_income,
            Actor::heating_need,
            Actor::home_minutes,
            Actor::hours,
            Actor::first_input_ticks,
            Actor::medical_minutes,
            Actor::public_pay,
            Actor::second_input_ticks,
            Actor::living_members,
            Actor::nutrition_need,
            Actor::occupied_plots,
            Actor::opening_gross_income,
            Actor::plan,
            Actor::research_minutes,
            Actor::sales,
            Actor::second_input,
            Actor::slots
        ),
        writes(
            Actor::consumed,
            Actor::crop_work,
            Actor::fatigue,
            Actor::finished_today,
            Actor::goods_consumed,
            Actor::goods_used,
            Actor::harvest_year,
            Actor::harvested_this_year,
            Actor::heating_served,
            Actor::household_output,
            Actor::income_forecast,
            Actor::inventory,
            Actor::pipeline,
            Actor::produced,
            Actor::scale_remainder,
            Actor::shortage,
            Actor::unscaled_produced,
            Actor::used
        )
    )]
    fn close_probe(input: Config<CloseInput>, members: Members) {
        let mut input = input.value;
        let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
        if members.item == 0 {
            ActorDay::new(0, 0).close_production(&mut input.control, &mut economy);
        }
    }

    #[test]
    fn shortages_keep_the_high_word_of_food_need_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(4, 42, Experiment::Baseline)?;
        let need = (1u64 << 33) + 10;
        let mut initial = scenario.initial()?;
        initial.set(Field::FoodNeed, 0, need);
        let mut simulation = Simulation::from_state(scenario, initial, device(64)?)?;
        let before = simulation.download()?;
        let device = &simulation.world.device;
        dispatch::<_, CloseInput>(
            device,
            close_probe,
            Tiling::whole(ITEMS, 1, device.workgroup()),
            |_| CloseInputLaunch {
                state: simulation.world.economy.state.buffer_arg(),
                actors: simulation.world.economy.actors.buffer_arg(),
                config: simulation.world.economy.config.launch(),
                control: simulation.world.economy.control.buffer_arg(),
            },
        );
        let closed = simulation.download()?;
        let consumed = closed.get(Field::Consumed, 0) - before.get(Field::Consumed, 0);
        assert_eq!(closed.get(Field::Shortage, 0), need - consumed);
        Ok(())
    }
}
