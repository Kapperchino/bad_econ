use bad_econ_economy::phases::*;
use bad_econ_economy::prelude::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::system::{
        AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling,
    };
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Experiment, Scenario};

    #[derive(CubeType, CubeLaunch)]
    struct CloseInput {
        state: Words,
        actors: ActorTable,
        config: EconomyConfig,
        control: Box<[u32]>,
    }

    struct CloseProbe;

    #[cube]
    impl Kernel for CloseProbe {
        type Input = CloseInput;

        fn execute(mut input: CloseInput, space: &Partitioning) {
            let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
            for group in space {
                for unit in &group {
                    if Members::of(space, &unit).item == 0 {
                        ActorDay::new(0, 0).close_production(&mut input.control, &mut economy);
                    }
                }
            }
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
        CloseProbe::launch_tiled(device, Tiling::whole(ITEMS, 1, device.workgroup()), |_| {
            CloseInputLaunch {
                state: simulation.world.economy.state.buffer_arg(),
                actors: simulation.world.economy.actors.buffer_arg(),
                config: simulation.world.economy.config.launch(),
                control: simulation.world.economy.control.buffer_arg(),
            }
        });
        let closed = simulation.download()?;
        let consumed = closed.get(Field::Consumed, 0) - before.get(Field::Consumed, 0);
        assert_eq!(closed.get(Field::Shortage, 0), need - consumed);
        Ok(())
    }
}
