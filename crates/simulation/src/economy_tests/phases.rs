#[cfg(test)]
pub(crate) mod tests {
    use crate::Simulation;
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Experiment, Field, Scenario};
    use bad_econ_economy::phases::actors::close_production;

    #[test]
    fn shortages_keep_the_high_word_of_food_need_on_gpu() -> Result<()> {
        let scenario = Scenario::baseline(4, 42, Experiment::Baseline)?;
        let need = (1u64 << 33) + 10;
        let mut initial = scenario.initial()?;
        initial.set(Field::FoodNeed, 0, need);
        let mut simulation = Simulation::from_state(scenario, initial, device(64)?)?;
        let before = simulation.download()?;
        simulation.world.play().run(close_production);
        let closed = simulation.download()?;
        let consumed = closed.get(Field::Consumed, 0) - before.get(Field::Consumed, 0);
        assert_eq!(closed.get(Field::Shortage, 0), need - consumed);
        Ok(())
    }
}
