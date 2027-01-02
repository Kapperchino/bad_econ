use crate::model::prelude::*;
use crate::{
    overall::{Level, ROWS_EACH, Source},
    system,
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{ColumnId, ColumnLoad, ColumnMarker},
    world::TableStore,
};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{
    Device,
    parallel::crew::Tally,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Members, Survey, SurveyKind, Tiling, dispatch},
};
use std::marker::PhantomData;

pub trait States: State {
    const COUNT: u32;
}

#[calculation]
pub trait State: ColumnLoad {
    fn index(&self) -> u32;
}

#[calculation]
pub fn take_word(words: &Words, at: u32) -> u32 {
    words.get(at)
}

#[calculation]
pub fn put_word(words: &mut Words, at: u32, word: u32) {
    words.set(at, word);
}

#[calculation]
pub fn state_code(word: u32) -> i32 {
    word as i32
}

#[calculation]
pub fn state_index(code: i32) -> u32 {
    code as u32
}

#[calculation]
pub fn state_vacant(code: i32) -> bool {
    code == 0
}

#[value(settings)]
struct CountInput {
    source: Words,
    target: Words,
    base: u32,
    stride: u32,
    count: u32,
    #[fixed]
    states: u32,
    #[fixed]
    from: Source,
}

#[system(threads)]
fn count_states(input: Config<CountInput>, members: Members) {
    let mut input = input.value;
    let states = const { input.states };
    let mut counts = filled::<u32>(0u32, const { states as usize });
    for step in 0..ROWS_EACH {
        let item = (members.group * ROWS_EACH + step) * members.width + members.unit;
        if item < input.count {
            match const { input.from } {
                Source::Column(span) => {
                    let state = input
                        .source
                        .get(input.base + const { span.start } * input.stride + item);
                    counts[min(state, states - 1) as usize] += 1;
                }
                Source::Reduced => {
                    for state in const { 0..states } {
                        counts[state as usize] += input.source.get(item * states + state);
                    }
                }
            }
        }
    }
    let mut tally = Tally::<u32>::idle();
    for state in const { 0..states } {
        let total = tally.prefix(counts[state as usize], &members).total;
        if members.unit == 0 {
            input.target.set(members.group * states + state, total);
        }
    }
}

pub struct CensusStore {
    counts: GpuBuffer,
}

impl CensusStore {
    pub fn build(device: &Device, table: &TableStore, column: ColumnId, states: u32) -> Self {
        let width = device.workgroup();
        let counts = Level::reduced(device, table, column, |level, groups| {
            let target = device.empty(groups * states as usize);
            dispatch(
                device,
                count_states,
                Tiling::whole(groups * width as usize, width),
                CountInputLaunch {
                    source: level.words.buffer_arg(),
                    target: target.buffer_arg(),
                    base: table.base as u32,
                    stride: table.stride as u32,
                    count: level.count as u32,
                    states,
                    from: level.from,
                },
            );
            target
        });
        Self { counts }
    }

    pub fn argument(&self, survey: Survey) -> BoundArgument {
        BoundArgument::new::<CensusInput>(
            &survey.label(),
            CensusInputLaunch {
                counts: self.counts.buffer_arg(),
            },
        )
    }
}

#[value(settings)]
struct CensusInput {
    counts: Words,
}

#[value]
pub struct Census<C: 'static> {
    counts: Words,
    #[fixed]
    column: PhantomData<C>,
}

#[calculation]
impl<C: ColumnMarker> Census<C>
where
    C::Value: State,
{
    #[allow(dead_code)]
    fn over(input: &CensusInput) -> Census<C> {
        Census::<C> {
            counts: input.counts.clone(),
            column: const { PhantomData },
        }
    }

    pub fn of(&self, state: C::Value) -> u32 {
        self.counts.get(state.index())
    }
}

impl<C: ColumnMarker<Value: States>> Census<C> {
    const SURVEY: Survey = Survey {
        column: C::ID,
        kind: SurveyKind::Census(<C::Value as States>::COUNT),
    };
}

impl<C: ColumnMarker> SystemParam for Census<C>
where
    C::Value: States,
{
    fn surveys() -> Vec<Survey> {
        vec![Self::SURVEY]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<CensusInput>(
            &Self::SURVEY.label(),
            CensusInputCompilationArg {
                counts: Words::standing(),
            },
        )])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Census::<C>::__expand_over(
            unit.scope,
            &unit.arguments.read::<CensusInput>(&Self::SURVEY.label()),
        )
    }
}
