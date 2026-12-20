use crate::{
    Ticks, system,
    system::{StandIn, StandIns, SystemParam, Unit},
    table::{Column, ColumnId, ColumnMarker, ColumnSpan},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    parallel::{Reduction, reduce},
    storage::{
        tiles::{Words, WordsExpand},
        words::narrowed,
    },
    system::{AsBufferArg, BoundArgument, Config, Members, Survey, SurveyKind, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

const ROWS_EACH: u32 = 16;
const SUM: u32 = 0;
const LEAST: u32 = 2;
const MOST: u32 = 4;
const SUMMARY_WORDS: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gauge {
    Whole,
    Decimal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    Column(ColumnSpan),
    Summaries,
}

#[cube]
trait Gauged: Numeric {
    fn cell(words: &Words, at: u32, #[comptime] width: u32) -> Self;
    fn load(words: &Words, at: u32) -> Self;
    fn save(words: &mut Words, at: u32, value: Self);
}

#[cube]
impl Gauged for u64 {
    fn cell(words: &Words, at: u32, #[comptime] width: u32) -> u64 {
        match comptime!(width) {
            1 => u64::cast_from(words.get(at)),
            _ => words.wide(at),
        }
    }

    fn load(words: &Words, at: u32) -> u64 {
        words.wide(at)
    }

    fn save(words: &mut Words, at: u32, value: u64) {
        words.set_amount(at, narrowed(value));
    }
}

#[cube]
impl Gauged for f32 {
    fn cell(words: &Words, at: u32, #[comptime] _width: u32) -> f32 {
        f32::reinterpret(words.get(at))
    }

    fn load(words: &Words, at: u32) -> f32 {
        f32::reinterpret(words.get(at))
    }

    fn save(words: &mut Words, at: u32, value: f32) {
        words.set(at, u32::reinterpret(value));
    }
}

#[derive(CubeType, CubeLaunch)]
struct SummaryInput {
    source: Words,
    target: Words,
    base: u32,
    stride: u32,
    count: u32,
    #[cube(comptime)]
    gauge: Gauge,
    #[cube(comptime)]
    from: Source,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Summary<T: Gauged> {
    sum: T,
    least: T,
    most: T,
}

#[cube]
impl<T: Gauged> Summary<T> {
    fn of(input: &SummaryInput, item: u32) -> Summary<T> {
        match comptime!(input.from) {
            Source::Column(span) => {
                let at = input.base
                    + comptime!(span.start) * input.stride
                    + item * comptime!(span.words);
                let value = T::cell(&input.source, at, comptime!(span.words));
                Summary::<T> {
                    sum: value,
                    least: value,
                    most: value,
                }
            }
            Source::Summaries => {
                let at = item * SUMMARY_WORDS;
                Summary::<T> {
                    sum: T::load(&input.source, at + SUM),
                    least: T::load(&input.source, at + LEAST),
                    most: T::load(&input.source, at + MOST),
                }
            }
        }
    }
}

#[cube]
fn summarise<T: Gauged>(input: &SummaryInput, members: &Members) {
    let mut target = input.target.clone();
    let mut sum = T::from_int(0);
    let mut least = T::max_value();
    let mut most = T::min_value();
    for step in 0..ROWS_EACH {
        let item = (members.group * ROWS_EACH + step) * members.width + members.unit;
        if item < input.count {
            let next = Summary::<T>::of(input, item);
            sum += next.sum;
            least = min(least, next.least);
            most = max(most, next.most);
        }
    }
    let sum = reduce::<T>(sum, comptime!(Reduction::Sum), members);
    let least = reduce::<T>(least, comptime!(Reduction::Minimum), members);
    let most = reduce::<T>(most, comptime!(Reduction::Maximum), members);
    if members.unit == 0 {
        let at = members.group * SUMMARY_WORDS;
        T::save(&mut target, at + SUM, sum);
        T::save(&mut target, at + LEAST, least);
        T::save(&mut target, at + MOST, most);
    }
}

#[system(threads)]
fn summarise_rows(input: Config<SummaryInput>, members: Members) {
    let input = input.value;
    match comptime!(input.gauge) {
        Gauge::Whole => summarise::<u64>(&input, &members),
        Gauge::Decimal => summarise::<f32>(&input, &members),
    }
}

struct Level {
    words: CubeTensor,
    count: usize,
}

pub struct OverallStore {
    summary: CubeTensor,
    rows: usize,
}

impl OverallStore {
    pub fn build(device: &Device, table: &TableStore, column: ColumnId, gauge: Gauge) -> Self {
        let width = device.workgroup() as usize;
        let each = width * ROWS_EACH as usize;
        let reduced = |source: &CubeTensor, count: usize, from: Source| {
            let groups = count.div_ceil(each).max(1);
            let target = device.empty(groups * SUMMARY_WORDS as usize);
            dispatch(
                device,
                summarise_rows,
                Tiling::whole(groups * width, width as u32),
                SummaryInputLaunch {
                    source: source.buffer_arg(),
                    target: target.buffer_arg(),
                    base: table.base as u32,
                    stride: table.stride as u32,
                    count: count as u32,
                    gauge,
                    from,
                },
            );
            Level {
                words: target,
                count: groups,
            }
        };
        let span = table.layout.span(column);
        let first = reduced(&table.buffer, table.rows, Source::Column(span));
        let levels = std::iter::successors(Some(first), |level| {
            (level.count > 1).then(|| reduced(&level.words, level.count, Source::Summaries))
        });
        Self {
            summary: levels.last().expect("a column has a first level").words,
            rows: table.rows,
        }
    }

    pub fn argument(&self, survey: Survey) -> BoundArgument {
        BoundArgument::new::<OverallInput>(
            &survey.label(),
            OverallInputLaunch {
                summary: self.summary.buffer_arg(),
                rows: self.rows as u32,
            },
        )
    }
}

#[derive(CubeType, CubeLaunch)]
#[allow(dead_code)]
pub struct OverallInput {
    summary: Words,
    rows: u32,
}

#[cube]
fn whole_at(summary: &Words, #[comptime] part: u32) -> u64 {
    summary.wide(comptime!(part))
}

#[cube]
fn decimal_at(summary: &Words, #[comptime] part: u32) -> f32 {
    f32::reinterpret(summary.get(comptime!(part)))
}

#[cube]
fn whole_mean(summary: &Words, rows: u32) -> f32 {
    f32::cast_from(summary.wide(SUM)) / f32::cast_from(max(rows, 1))
}

#[cube]
fn decimal_mean(summary: &Words, rows: u32) -> f32 {
    f32::reinterpret(summary.get(SUM)) / f32::cast_from(max(rows, 1))
}

pub trait Measured: Column {
    const GAUGE: Gauge;
    type Sum: CubeType + 'static;

    fn sum(scope: &Scope, summary: &WordsExpand) -> <Self::Sum as CubeType>::ExpandType;
    fn part(scope: &Scope, summary: &WordsExpand, part: u32) -> Self::ExpandType;
    fn mean(scope: &Scope, summary: &WordsExpand, rows: NativeExpand<u32>) -> NativeExpand<f32>;
}

impl Measured for f32 {
    const GAUGE: Gauge = Gauge::Decimal;
    type Sum = f32;

    fn sum(scope: &Scope, summary: &WordsExpand) -> NativeExpand<f32> {
        decimal_at::expand(scope, summary, SUM)
    }

    fn part(scope: &Scope, summary: &WordsExpand, part: u32) -> NativeExpand<f32> {
        decimal_at::expand(scope, summary, part)
    }

    fn mean(scope: &Scope, summary: &WordsExpand, rows: NativeExpand<u32>) -> NativeExpand<f32> {
        decimal_mean::expand(scope, summary, rows)
    }
}

macro_rules! measured_whole {
    ($($value:ty = $read:ident),+) => {
        $(
            impl Measured for $value {
                const GAUGE: Gauge = Gauge::Whole;
                type Sum = u64;

                fn sum(scope: &Scope, summary: &WordsExpand) -> NativeExpand<u64> {
                    whole_at::expand(scope, summary, SUM)
                }

                fn part(scope: &Scope, summary: &WordsExpand, part: u32) -> Self::ExpandType {
                    $read::expand(scope, whole_at::expand(scope, summary, part))
                }

                fn mean(
                    scope: &Scope,
                    summary: &WordsExpand,
                    rows: NativeExpand<u32>,
                ) -> NativeExpand<f32> {
                    whole_mean::expand(scope, summary, rows)
                }
            }
        )+
    };
}

#[cube]
fn as_word(value: u64) -> u32 {
    u32::cast_from(value)
}

#[cube]
fn as_flag(value: u64) -> bool {
    value != 0u64
}

#[cube]
fn as_wide(value: u64) -> u64 {
    value
}

measured_whole!(
    u32 = as_word,
    u64 = as_wide,
    bool = as_flag,
    Ticks = narrowed
);

pub trait Surveyed: ColumnMarker {
    type Reading: Measured;
    type Sum: CubeType + 'static;
}

impl<C: ColumnMarker> Surveyed for C
where
    C::Value: Measured,
{
    type Reading = C::Value;
    type Sum = <C::Value as Measured>::Sum;
}

#[derive(CubeType)]
pub struct Overall<C: Surveyed> {
    pub sum: C::Sum,
    pub least: C::Reading,
    pub most: C::Reading,
    pub mean: f32,
    pub count: u32,
}

impl<C: Surveyed> Overall<C> {
    const SURVEY: Survey = Survey {
        column: C::ID,
        kind: SurveyKind::Overall,
    };
}

impl<C> SystemParam for Overall<C>
where
    C: Surveyed<Sum = <<C as Surveyed>::Reading as Measured>::Sum>,
{
    fn surveys() -> Vec<Survey> {
        vec![Self::SURVEY]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<OverallInput>(
            &Self::SURVEY.label(),
            OverallInputCompilationArg {
                summary: Words::standing(),
                rows: Default::default(),
            },
        )])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        let input = unit.arguments.read::<OverallInput>(&Self::SURVEY.label());
        let summary = &input.summary;
        OverallExpand {
            sum: C::Reading::sum(unit.scope, summary),
            least: C::Reading::part(unit.scope, summary, LEAST),
            most: C::Reading::part(unit.scope, summary, MOST),
            mean: C::Reading::mean(unit.scope, summary, input.rows),
            count: input.rows,
        }
    }
}
