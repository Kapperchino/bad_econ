use crate::configuration::Configuration;

use crate::*;
use bad_econ_compute::Device;
use bad_econ_domain::{RetailAccount, RetailHistory};
use bad_econ_world::columns::retail_field;
use bad_econ_compute::system::{Kernel, Partitioning};
use burn_wgpu::CubeTensor;

pub(crate) const DAILY_RESETS: [Field; 12] = [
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

pub(crate) fn launch(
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
            Tiling::whole(ITEMS, count, device.workgroup()),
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

#[derive(CubeType, CubeLaunch)]
struct OpeningInput {
    state: Words,
    config: EconomyConfig,
    control: Box<[u32]>,
    day: u32,
    #[cube(comptime)]
    stage: OpeningStage,
}

struct OpeningSystem;

#[cube]
impl Kernel for OpeningSystem {
    type Input = OpeningInput;

    fn execute(mut input: OpeningInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                opening(
                    &mut input.state,
                    &input.config,
                    &mut input.control,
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
    control: &mut [u32],
    day: u32,
    #[comptime] stage: OpeningStage,
    members: &Members,
) {
    let index = members.item;
    match stage {
        OpeningStage::Actors => {
            if index < config.actors {
                let transit = config.coordinate(field_word(Field::Transit), index);
                let mut total = read_ticks(state, transit);
                for good in 0..Good::COUNT as u32 {
                    let slot = config.delivery_column(good, day % config.ring);
                    total = minus(total, read_ticks(state, config.coordinate(slot, index)));
                }
                store(state, transit, total);
                for field in DAILY_RESETS {
                    store(
                        state,
                        config.coordinate(comptime!(field as u32), index),
                        zero(),
                    );
                }
                store(
                    state,
                    config.coordinate(
                        config.fields - comptime!(RetailHistory::PriorSales.offset() as u32),
                        index,
                    ),
                    zero(),
                );
            }
        }
        OpeningStage::Goods => {
            let actor = index % config.actors;
            let good = index / config.actors;
            if good < Good::COUNT as u32 {
                store(
                    state,
                    config.coordinate(
                        retail_field(config, good + 1, comptime!(RetailAccount::Sold)),
                        actor,
                    ),
                    zero(),
                );
                store(
                    state,
                    config.coordinate(
                        retail_field(config, good + 1, comptime!(RetailAccount::SoldFinal)),
                        actor,
                    ),
                    zero(),
                );
                let slot =
                    config.coordinate(config.delivery_column(good, day % config.ring), actor);
                let inventory =
                    config.coordinate(indexed_good_column(GoodAccount::Inventory, good), actor);
                let transit =
                    config.coordinate(indexed_good_column(GoodAccount::Transit, good), actor);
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
