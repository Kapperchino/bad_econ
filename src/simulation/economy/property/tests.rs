use super::*;
use crate::domain::{Experiment, Position, Scenario};
use crate::simulation::system::Partitioning;
use crate::simulation::{
    economy::configuration::Configuration, encode, gpu::control::ControlBuffer,
    parallel::bits::pack_pair, storage::flags::ControlLayout,
};
use anyhow::Result;
use bytemuck::Zeroable;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Selection {
    Serial,
    Bulk,
}

#[derive(CubeType, CubeLaunch)]
struct ConsolidationInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    spatial: Box<[u32]>,
    config: EconomySettings,
    control: Box<[Atomic<u32>]>,
    farm: u32,
    required: u32,
    #[cube(comptime)]
    selection: Selection,
}

#[derive(CubeType)]
struct ConsolidationTiles {
    state: Words,
    actors: ActorTable,
    spatial: Words,
    config: EconomyConfig,
    control: Box<[Atomic<u32>]>,
    farm: u32,
    required: u32,
    #[cube(comptime)]
    selection: Selection,
}

#[cube]
impl ConsolidationTiles {
    fn of(input: ConsolidationInput) -> ConsolidationTiles {
        ConsolidationTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            spatial: Words::buffer(&input.spatial),
            config: EconomyConfig::of(input.config),
            control: input.control,
            farm: input.farm,
            required: input.required,
            selection: comptime!(input.selection),
        }
    }
}

struct ConsolidationCheck;

#[cube]
impl Kernel for ConsolidationCheck {
    type Input = ConsolidationInput;

    fn execute(input: ConsolidationInput, space: &Partitioning) {
        let input = ConsolidationTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let mut economy = EconomyView::new(&input.state, &input.actors, &input.config);
                match comptime!(input.selection) {
                    Selection::Serial => consolidate_serial(
                        &mut economy,
                        &input.control,
                        input.farm,
                        input.required,
                        &members,
                    ),
                    Selection::Bulk => consolidate_farm(
                        &mut economy,
                        &input.spatial,
                        &input.control,
                        input.farm,
                        input.required,
                        &members,
                    ),
                }
            }
        }
    }
}

#[test]
fn bulk_consolidation_preserves_nearest_whole_grants_and_ties_on_gpu() -> Result<()> {
    let mut config = Scenario::industrial(513, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.search_radius = 50;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    let farms = initial
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind == crate::domain::ActorKind::Firm(Good::Grain))
        .map(|(index, _)| index)
        .take(2)
        .collect::<Vec<_>>();
    assert_eq!(farms.len(), 2);
    for household in 0..513 {
        let mut actor = initial.actors.at(household);
        actor.position = match household {
            400.. => Position { x: 900, y: 900 },
            _ => Position {
                x: 96 + household as u32 % 9,
                y: 97 + household as u32 % 7,
            },
        };
        initial.actors.set(household, actor);
        initial.set(Field::LandPlots, household, household as u64 % 5);
        initial.set(Field::CropWork, household, 100);
    }
    for &farm in &farms {
        let mut actor = initial.actors.at(farm);
        actor.position = Position { x: 100, y: 100 };
        initial.actors.set(farm, actor);
    }
    let workgroup = 64;
    let device = crate::simulation::tests::device(workgroup)?;
    let config = Configuration::new(&device, &scenario, &initial);
    let spatial = device.tensor(&SpatialIndex::new(&scenario, &initial).words);
    let actors = device.tensor(&ActorMetadataRows::from_actors(&scenario, &initial.actors).words());
    for required in [0, 1, 3, 127, 255, 257, 1024, u32::MAX] {
        let mut results = Vec::new();
        for selection in [Selection::Serial, Selection::Bulk] {
            let state = device.tensor(bytemuck::cast_slice(&encode(&initial.values)));
            let control = ControlBuffer::new(&device);
            for &farm in &farms {
                ConsolidationCheck::launch_tiled(
                    &device,
                    Tiling::whole(ITEMS, workgroup as usize, workgroup),
                    |_| ConsolidationInputLaunch {
                        state: state.buffer_arg(),
                        actors: actors.buffer_arg(),
                        spatial: spatial.buffer_arg(),
                        config: config.launch(),
                        control: control.tensor().buffer_arg(),
                        farm: farm as u32,
                        required,
                        selection,
                    },
                );
            }
            results.push(device.read(&state)?);
            assert_eq!(control.read(&device)?.layout()?, ControlLayout::zeroed());
        }
        assert_eq!(results[0], results[1], "{workgroup} {required}");
    }
    Ok(())
}
#[cube]
fn consolidate_serial(
    economy: &mut EconomyView<'_>,
    control: &[Atomic<u32>],
    farm: u32,
    required: u32,
    members: &Members,
) {
    let config = economy.ledger.config;
    let mut remaining = required;
    while remaining > 0 {
        let selected = nearest_farmer(&*economy, farm, members);
        if selected < config.actors {
            let plots = economy.ledger.value(Field::LandPlots, selected);
            sync_storage();
            if members.unit == 0 {
                economy
                    .ledger
                    .increase(control, Field::OccupiedPlots, farm, plots);
                economy
                    .ledger
                    .increase(control, Field::DisplacedPlots, selected, plots);
                economy.ledger.set_number(Field::LandPlots, selected, 0);
                economy.ledger.set_number(Field::CropWork, selected, 0);
                PropertySite::new(selected).discard_grain(&mut economy.ledger, control);
            }
            remaining = max(remaining, plots.extract(LOW_WORD)) - plots.extract(LOW_WORD);
        } else {
            remaining = 0;
        }
        sync_storage();
    }
}

#[cube]
fn nearest_farmer(economy: &EconomyView<'_>, farm: u32, members: &Members) -> u32 {
    let config = economy.ledger.config;
    let mut nearest = u64::new(comptime!(u64::MAX as i64));
    let mut household = members.unit;
    while household < config.actors {
        let plots = economy.ledger.number(Field::LandPlots, household);
        let trip = economy.actors.distance(farm, household);
        let eligible = economy.actors.kind(household).is_household()
            && plots > 0
            && trip <= config.search_radius;
        let rank = pack_pair(trip, household);
        nearest = min(nearest, select(eligible, rank, u64::MAX));
        household += members.width;
    }
    let mut ranks = Shared::<[u64]>::new_slice(256usize);
    ranks[members.unit as usize] = nearest;
    sync_cube();
    let mut stride = members.width / 2;
    while stride > 0 {
        if members.unit < stride {
            ranks[members.unit as usize] = min(
                ranks[members.unit as usize],
                ranks[(members.unit + stride) as usize],
            );
        }
        sync_cube();
        stride /= 2;
    }
    u32::cast_from(ranks[0])
}
