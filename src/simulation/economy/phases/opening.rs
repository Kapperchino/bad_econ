use crate::simulation::economy::*;
use crate::simulation::system::{Kernel, Partitioning};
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
        OpeningSystem::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup),
            |_| OpeningInputLaunch {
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
fn coordinate(config: &EconomyConfig, field: u32, actor: u32) -> u32 {
    config.coordinate(field, actor)
}

#[derive(CubeType, CubeLaunch)]
struct OpeningInput {
    state: Box<[u32]>,
    config: EconomySettings,
    control: Box<[Atomic<u32>]>,
    day: u32,
    #[cube(comptime)]
    stage: OpeningStage,
}

#[derive(CubeType)]
struct OpeningTiles {
    state: Words,
    config: EconomyConfig,
    control: Box<[Atomic<u32>]>,
    day: u32,
    #[cube(comptime)]
    stage: OpeningStage,
}

#[cube]
impl OpeningTiles {
    fn of(input: OpeningInput) -> OpeningTiles {
        OpeningTiles {
            state: Words::buffer(&input.state),
            config: EconomyConfig::of(input.config),
            control: input.control,
            day: input.day,
            stage: comptime!(input.stage),
        }
    }
}

struct OpeningSystem;

#[cube]
impl Kernel for OpeningSystem {
    type Input = OpeningInput;

    fn execute(input: OpeningInput, space: &Partitioning) {
        let mut input = OpeningTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                opening(
                    &mut input.state,
                    &input.config,
                    &input.control,
                    input.day,
                    comptime!(input.stage),
                    &members,
                );
            }
        }
    }
}

#[cube]
fn opening(
    state: &mut Words,
    config: &EconomyConfig,
    control: &[Atomic<u32>],
    day: u32,
    #[comptime] stage: OpeningStage,
    members: &Members,
) {
    let index = members.item;
    match stage {
        OpeningStage::Actors => {
            if index < config.actors {
                let transit = coordinate(config, field_word(Field::Transit), index);
                let mut total = read_ticks(state, transit);
                for good in 0..Good::COUNT as u32 {
                    let slot = config.delivery_column(good, day % config.ring);
                    total = minus(total, read_ticks(state, coordinate(config, slot, index)));
                }
                store(state, transit, total);
                for field in DAILY_RESETS {
                    store(
                        state,
                        coordinate(config, comptime!(field as u32), index),
                        zero(),
                    );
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
                let delivery = read_ticks(state, slot);
                if !equal(delivery, zero()) {
                    let received = plus(read_ticks(state, inventory), delivery);
                    received.faults.record(control);
                    store(state, inventory, received.value);
                    let available = read_ticks(state, transit);
                    if lt(available, delivery) {
                        KernelFaults::new(comptime!(FaultFlags::TRANSIT_UNDERFLOW)).record(control);
                    }
                    store(state, transit, minus(available, delivery));
                    store(state, slot, zero());
                }
            }
        }
    }
}
