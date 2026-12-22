use crate::{
    system,
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{ColumnId, ColumnLoad, ColumnMarker, ColumnSpan},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    parallel::crew::Tally,
    storage::tiles::Words,
    system::{AsBufferArg, BoundArgument, Config, Members, Survey, SurveyKind, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::marker::PhantomData;

const ROWS_EACH: u32 = 16;

pub trait States: State {
    const COUNT: u32;
}

#[cube]
pub trait State: ColumnLoad {
    fn index(&self) -> u32;
}

#[cube]
pub fn take_word(words: &Words, at: u32) -> u32 {
    words.get(at)
}

#[cube]
pub fn put_word(words: &mut Words, at: u32, word: u32) {
    words.set(at, word);
}

#[cube]
pub fn state_code(word: u32) -> i32 {
    i32::cast_from(word)
}

#[cube]
pub fn state_index(code: i32) -> u32 {
    u32::cast_from(code)
}

#[cube]
pub fn state_vacant(code: i32) -> bool {
    code == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    Column(ColumnSpan),
    Counts,
}

#[derive(CubeType, CubeLaunch)]
struct CountInput {
    source: Words,
    target: Words,
    base: u32,
    stride: u32,
    count: u32,
    #[cube(comptime)]
    states: u32,
    #[cube(comptime)]
    from: Source,
}

#[system(threads)]
fn count_states(input: Config<CountInput>, members: Members) {
    let mut input = input.value;
    let states = comptime!(input.states);
    let mut counts = Array::<u32>::new(states as usize);
    #[unroll]
    for state in 0..states {
        counts[state as usize] = 0u32;
    }
    for step in 0..ROWS_EACH {
        let item = (members.group * ROWS_EACH + step) * members.width + members.unit;
        if item < input.count {
            match comptime!(input.from) {
                Source::Column(span) => {
                    let state = input
                        .source
                        .get(input.base + comptime!(span.start) * input.stride + item);
                    counts[min(state, states - 1) as usize] += 1;
                }
                Source::Counts =>
                {
                    #[unroll]
                    for state in 0..states {
                        counts[state as usize] += input.source.get(item * states + state);
                    }
                }
            }
        }
    }
    let mut tally = Tally::<u32>::idle();
    #[unroll]
    for state in 0..states {
        let total = tally.prefix(counts[state as usize], &members).total;
        if members.unit == 0 {
            input.target.set(members.group * states + state, total);
        }
    }
}

struct Level {
    words: CubeTensor,
    count: usize,
}

pub struct CensusStore {
    counts: CubeTensor,
}

impl CensusStore {
    pub fn build(device: &Device, table: &TableStore, column: ColumnId, states: u32) -> Self {
        let width = device.workgroup() as usize;
        let each = width * ROWS_EACH as usize;
        let counted = |source: &CubeTensor, count: usize, from: Source| {
            let groups = count.div_ceil(each).max(1);
            let target = device.empty(groups * states as usize);
            dispatch(
                device,
                count_states,
                Tiling::whole(groups * width, width as u32),
                CountInputLaunch {
                    source: source.buffer_arg(),
                    target: target.buffer_arg(),
                    base: table.base as u32,
                    stride: table.stride as u32,
                    count: count as u32,
                    states,
                    from,
                },
            );
            Level {
                words: target,
                count: groups,
            }
        };
        let span = table.layout.span(column);
        let first = counted(&table.buffer, table.rows, Source::Column(span));
        let levels = std::iter::successors(Some(first), |level| {
            (level.count > 1).then(|| counted(&level.words, level.count, Source::Counts))
        });
        Self {
            counts: levels.last().expect("a column has a first level").words,
        }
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

#[derive(CubeType, CubeLaunch)]
struct CensusInput {
    counts: Words,
}

#[derive(CubeType)]
pub struct Census<C: 'static> {
    counts: Words,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> Census<C>
where
    C::Value: State,
{
    #[allow(dead_code)]
    fn over(input: &CensusInput) -> Census<C> {
        Census::<C> {
            counts: input.counts.clone(),
            column: comptime!(PhantomData),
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
