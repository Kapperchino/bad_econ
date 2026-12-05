use crate::domain::enterprise::{EnterpriseModel, EnterpriseState};
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::*;
use crate::simulation::system::{Partitioning, Pipeline};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum QuoteStage {
    Reset,
    Post,
}

#[derive(CubeType, CubeLaunch)]
struct QuoteInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    #[cube(comptime)]
    stage: QuoteStage,
}

#[derive(CubeType)]
struct QuoteTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    #[cube(comptime)]
    stage: QuoteStage,
}

#[cube]
impl QuoteTiles {
    fn of(input: QuoteInput) -> QuoteTiles {
        QuoteTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            config: EconomyConfig::of(input.config),
            stage: comptime!(input.stage),
        }
    }
}

struct PostQuote;

type ConstructionQuotes = Pipeline<QuoteInput, gpu_passes![PostQuote]>;

#[cube]
impl GpuPass<QuoteInput> for PostQuote {
    type Output = ();

    fn execute(input: QuoteInput, space: &Partitioning) {
        let input = QuoteTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                let config = economy.ledger.config;
                let index = members.item;
                let firm = config.first_firm + index;
                match comptime!(input.stage) {
                    QuoteStage::Reset => {
                        if index == 0 {
                            config.clear_construction_quote();
                        }
                    }
                    QuoteStage::Post => {
                        if firm < config.actors
                            && economy.actors.kind(firm).produces(Good::Construction)
                            && economy.ledger.number(Field::EnterpriseModel, firm)
                                == comptime!(EnterpriseModel::Producer as u32)
                            && economy
                                .ledger
                                .code::<EnterpriseState>(firm)
                                .is(EnterpriseState::Operating)
                        {
                            config
                                .post_construction_quote(economy.ledger.number(Field::Price, firm));
                        }
                    }
                }
            }
        }
    }
}

pub(in crate::simulation) fn refresh(
    DeviceEconomy {
        device,
        state,
        actors,
        config,
    }: DeviceEconomy<'_>,
) {
    for stage in [QuoteStage::Reset, QuoteStage::Post] {
        ConstructionQuotes::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                match stage {
                    QuoteStage::Reset => 1,
                    QuoteStage::Post => (config.actors - config.first_firm).max(1) as usize,
                },
                device.workgroup,
            ),
            |_| QuoteInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                stage,
            },
        );
    }
}

#[cube]
pub(in crate::simulation) fn cost(config: &EconomyConfig, units: u32) -> Ticks {
    let quote = config.construction_quote();
    times32(
        units,
        select(
            quote == u32::MAX,
            config.opening_price(comptime!(Good::Construction as u32 - 1)),
            quote,
        ),
    )
}
