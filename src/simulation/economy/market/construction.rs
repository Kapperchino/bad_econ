use crate::domain::enterprise::{EnterpriseModel, EnterpriseState};
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum QuoteStage {
    Reset,
    Post,
}

#[derive(CubeType, CubeLaunch)]
struct QuoteInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    #[cube(comptime)]
    stage: QuoteStage,
}

struct ConstructionQuotes;
struct PostQuote;

impl System for ConstructionQuotes {
    type Input = QuoteInput;
    type Passes = gpu_passes![PostQuote];
}

#[cube]
impl GpuPass<QuoteInput> for PostQuote {
    type Output = ();

    fn execute(mut input: QuoteInput) {
        let economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
        post(&economy, comptime!(input.stage));
    }
}

#[cube]
fn post(economy: &EconomyView<'_>, #[comptime] stage: QuoteStage) {
    let config = economy.ledger.config;
    let index = ABSOLUTE_POS as u32;
    let firm = config.first_firm + index;
    match stage {
        QuoteStage::Reset => {
            if index == 0 {
                config.clear_construction_quote();
            }
        }
        QuoteStage::Post => {
            if firm < config.actors
                && economy.actors.kind(firm).output() == comptime!(Good::Construction as u32)
                && economy.ledger.number(Field::EnterpriseModel, firm)
                    == comptime!(EnterpriseModel::Producer as u32)
                && economy.ledger.number(Field::EnterpriseStatus, firm)
                    == comptime!(EnterpriseState::Operating as u32)
            {
                config.post_construction_quote(economy.ledger.number(Field::Price, firm));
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
    [QuoteStage::Reset, QuoteStage::Post]
        .into_iter()
        .for_each(|stage| {
            ConstructionQuotes::launch_elements(
                device,
                match stage {
                    QuoteStage::Reset => 1,
                    QuoteStage::Post => (config.actors - config.first_firm).max(1) as usize,
                },
                QuoteInputLaunch {
                    state: state.buffer_arg(),
                    actors: actors.buffer_arg(),
                    config: config.launch(),
                    stage,
                },
            );
        });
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
