use crate::domain::enterprise::{EnterpriseModel, EnterpriseState};
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::*;
use crate::simulation::system::{Partitioning, Pipeline};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum QuoteStage {
    Post,
    Fold,
}

#[derive(CubeType, CubeLaunch)]
struct QuoteInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomySettings,
    tables: MarketTables,
    cells: Box<[u32]>,
    #[cube(comptime)]
    stage: QuoteStage,
}

#[derive(CubeType)]
struct QuoteTiles {
    state: Words,
    actors: ActorTable,
    config: EconomyConfig,
    tables: MarketTables,
    cells: Words,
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
            tables: input.tables,
            cells: Words::buffer(&input.cells),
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
        let mut input = QuoteTiles::of(input);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let economy = EconomyView::new(&input.state, &input.actors, &input.config);
                let config = economy.ledger.config;
                match comptime!(input.stage) {
                    QuoteStage::Post => {
                        let firm = config.first_firm + members.item;
                        let mut quote = max_word();
                        if firm < config.actors
                            && economy.actors.kind(firm).produces(Good::Construction)
                            && economy.ledger.number(Field::EnterpriseModel, firm)
                                == comptime!(EnterpriseModel::Producer as u32)
                            && economy
                                .ledger
                                .code::<EnterpriseState>(firm)
                                .is(EnterpriseState::Operating)
                        {
                            quote = economy.ledger.number(Field::Price, firm);
                        }
                        let lowest =
                            parallel::reduce::<u32>(quote, comptime!(Reduction::Minimum), &members);
                        if members.unit == 0 {
                            input.cells.set(members.group, lowest);
                        }
                    }
                    QuoteStage::Fold => {
                        let groups =
                            ceildiv(max(config.actors - config.first_firm, 1), members.width);
                        let mut lowest = max_word();
                        let mut cell = members.unit;
                        while cell < groups {
                            lowest = min(lowest, input.cells.get(cell));
                            cell += members.width;
                        }
                        let lowest = parallel::reduce::<u32>(
                            lowest,
                            comptime!(Reduction::Minimum),
                            &members,
                        );
                        if members.unit == 0 {
                            input.tables.set_construction_quote(lowest);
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
    let firms = (config.actors - config.first_firm).max(1) as usize;
    let cells = device.empty(firms.div_ceil(device.workgroup as usize));
    for stage in [QuoteStage::Post, QuoteStage::Fold] {
        ConstructionQuotes::launch_tiled(
            device,
            Tiling::whole(
                ITEMS,
                match stage {
                    QuoteStage::Post => firms,
                    QuoteStage::Fold => device.workgroup as usize,
                },
                device.workgroup,
            ),
            |_| QuoteInputLaunch {
                state: state.buffer_arg(),
                actors: actors.buffer_arg(),
                config: config.launch(),
                tables: config.tables(),
                cells: cells.buffer_arg(),
                stage,
            },
        );
    }
}

#[cube]
pub(in crate::simulation) fn cost(tables: &MarketTables, units: u32) -> Ticks {
    let quote = tables.construction_quote();
    times32(
        units,
        select(
            quote == u32::MAX,
            tables.opening_price(comptime!(Good::Construction as u32 - 1)),
            quote,
        ),
    )
}
