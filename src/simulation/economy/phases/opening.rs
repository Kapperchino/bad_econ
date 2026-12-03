use crate::simulation::economy::*;
use crate::simulation::system::Kernel;
use crate::simulation::{Device, economy::configuration::Configuration};
use burn_wgpu::CubeTensor;

pub(in crate::simulation::economy) const DAILY_RESETS: [Field; 12] = [
    Field::Employed,
    Field::Employer,
    Field::Sales,
    Field::OutboundFreight,
    Field::GrainSales,
    Field::Unfilled,
    Field::Shortage,
    Field::Purchased,
    Field::Hours,
    Field::CartageIncome,
    Field::HomeMinutes,
    Field::ResearchMinutes,
];

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum OpeningStage {
    Actors,
    Goods,
}

pub(in crate::simulation) fn launch(
    device: &Device,
    state: &CubeTensor,
    config: &Configuration,
    control: &CubeTensor,
    day: u32,
) {
    for stage in [OpeningStage::Actors, OpeningStage::Goods] {
        let count = match stage {
            OpeningStage::Actors => config.actors as usize,
            OpeningStage::Goods => config.actors as usize * Good::COUNT,
        };
        OpeningSystem::launch_elements(
            device,
            count,
            OpeningInputLaunch {
                state: state.buffer_arg(),
                config: config.launch(),
                control: control.buffer_arg(),
                day,
                stage,
            },
        );
    }
}

#[cube]
fn coordinate(config: &EconomyConfig, field: u32, actor: u32) -> usize {
    config.coordinate(field, actor) as usize
}

#[derive(CubeType, CubeLaunch)]
struct OpeningInput {
    state: Box<[Ticks]>,
    config: EconomyConfig,
    control: Box<[Atomic<u32>]>,
    day: u32,
    #[cube(comptime)]
    stage: OpeningStage,
}

struct OpeningSystem;

#[cube]
impl Kernel for OpeningSystem {
    type Input = OpeningInput;

    fn execute(mut input: OpeningInput) {
        opening(
            &mut input.state,
            &input.config,
            &input.control,
            input.day,
            comptime!(input.stage),
        );
    }
}

#[cube]
fn opening(
    state: &mut [Ticks],
    config: &EconomyConfig,
    control: &[Atomic<u32>],
    day: u32,
    #[comptime] stage: OpeningStage,
) {
    let index = ABSOLUTE_POS as u32;
    match stage {
        OpeningStage::Actors => {
            if index < config.actors {
                let transit = coordinate(config, comptime!(Field::Transit as u32), index);
                let mut total = state[transit];
                for good in 0..Good::COUNT as u32 {
                    let slot = config.delivery_column(good, day % config.ring);
                    total = minus(total, state[coordinate(config, slot, index)]);
                }
                state[transit] = total;
                for field in DAILY_RESETS {
                    state[coordinate(config, comptime!(field as u32), index)] = zero();
                }
            }
        }
        OpeningStage::Goods => {
            let actor = index % config.actors;
            let good = index / config.actors;
            if good < Good::COUNT as u32 {
                let slot = coordinate(
                    config,
                    config.delivery_column(good, day % config.ring),
                    actor,
                );
                let inventory = coordinate(
                    config,
                    indexed_good_column(GoodAccount::Inventory, good),
                    actor,
                );
                let transit = coordinate(
                    config,
                    indexed_good_column(GoodAccount::Transit, good),
                    actor,
                );
                let delivery = state[slot];
                if !equal(delivery, zero()) {
                    let received = plus(state[inventory], delivery);
                    received.faults.record(control);
                    state[inventory] = received.value;
                    let available = state[transit];
                    if lt(available, delivery) {
                        KernelFaults::new(comptime!(FaultFlags::TRANSIT_UNDERFLOW)).record(control);
                    }
                    state[transit] = minus(available, delivery);
                    state[slot] = zero();
                }
            }
        }
    }
}
