use super::ledger::{Entry, Ledger};
use crate::Device;
use anyhow::{Context, Result};
use bad_econ_timing::{Batch, Bounds, Listening, Run, Span, Tag, Traced};
use cubecl_runtime::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};
use std::{sync::Arc, time::Duration};

const PATIENCE: Duration = Duration::from_secs(5);

struct Keeping<'a> {
    device: &'a Device,
    ledger: Arc<Ledger>,
}

impl<'a> Keeping<'a> {
    fn on(device: &'a Device) -> Self {
        let ledger = Arc::new(Ledger::default());
        device.meter.keep(ledger.clone());
        Self { device, ledger }
    }
}

impl Drop for Keeping<'_> {
    fn drop(&mut self) {
        self.device.meter.put_away();
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TimedPass<'a> {
    pub span: Span,
    pub runs: &'a [Run],
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub entries: Vec<Option<Entry>>,
    pub traced: Traced,
    pub clock: Bounds,
    pub cores: usize,
}

fn tagged(batch: &Batch) -> bool {
    batch
        .passes
        .iter()
        .flat_map(|pass| &pass.runs)
        .any(|run| run.tag != Tag::NONE)
}

impl Trace {
    pub fn of<T>(device: &Device, work: impl FnOnce() -> T) -> Result<(T, Self)> {
        device.sync()?;
        let listening = Listening::open().context("another profile is being taken")?;
        let collector = StatisticsCollector::new();
        let compiling_in_place = ProcessModeOverride::new(ProcessMode::Execute, &collector);
        let keeping = Keeping::on(device);
        let outcome = work();
        let ledger = keeping.ledger.clone();
        drop(keeping);
        drop(compiling_in_place);
        device.sync()?;
        let trace = Self::new(ledger.take(), listening.close(PATIENCE), device.cores());
        if let Some(reason) = trace.traced.lane_errors.first() {
            Err(anyhow::anyhow!("Metal lane capture failed for {reason}"))?;
        }
        Ok((outcome, trace))
    }

    fn new(entries: Vec<Option<Entry>>, traced: Traced, cores: usize) -> Self {
        let batches = traced.batches.into_iter().filter(tagged);
        let traced = Traced {
            batches: batches.collect(),
            ..traced
        };
        Self {
            entries,
            clock: traced
                .batches
                .iter()
                .map(Batch::bounds)
                .fold(Bounds::UNKNOWN, Bounds::joined),
            traced,
            cores,
        }
    }

    pub fn entry(&self, tag: Tag) -> Option<&Entry> {
        self.entries.get(tag.index().checked_sub(1)?)?.as_ref()
    }

    pub fn tagged(&self) -> impl Iterator<Item = (Tag, &Entry)> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| Some((Tag::at(index + 1), entry.as_ref()?)))
    }

    pub fn passes(&self) -> impl Iterator<Item = TimedPass<'_>> {
        let ahead = self.clock.ahead();
        self.traced
            .batches
            .iter()
            .flat_map(|batch| &batch.passes)
            .map(move |pass| TimedPass {
                span: pass.span.on_host(ahead),
                runs: &pass.runs,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::ledger::{Doing, Scope},
        storage::tiles::Words,
        system,
        system::{AsBufferArg, Config, Members, Tiling, dispatch},
        testing,
    };
    use bad_econ_timing::{Effort, QueueOperation, Work};
    use burn_wgpu::CubeTensor;
    use cubecl::prelude::*;

    const ROWS: usize = 1 << 16;
    const PAUSE: Duration = Duration::from_millis(30);

    #[derive(CubeType, CubeLaunch)]
    struct ChurnInput {
        words: Words,
        turns: u32,
    }

    #[system(threads)]
    fn churn(input: Config<ChurnInput>, members: Members) {
        let mut input = input.value;
        let mut word = input.words.get(members.item);
        for turn in 0..input.turns {
            word = word * 1_664_525 + turn;
        }
        input.words.set(members.item, word);
    }

    fn churned(device: &Device, words: &CubeTensor, tiling: Tiling) {
        dispatch(
            device,
            churn,
            tiling,
            ChurnInputLaunch {
                words: words.buffer_arg(),
                turns: 2_000,
            },
        );
    }

    fn launches(trace: &Trace) -> Vec<(Option<usize>, Span, u64)> {
        let launched = trace.passes().flat_map(|pass| {
            pass.runs.iter().filter_map(move |run| match run.work {
                Work::Launch { groups } => Some((run.tag, pass.span, groups)),
                Work::Uncounted | Work::Write | Work::Copy => None,
            })
        });
        launched
            .filter_map(
                |(tag, span, groups)| match &trace.entries[tag.index() - 1] {
                    Some(Entry {
                        doing: Doing::Launch { rows, .. },
                        ..
                    }) => Some((*rows, span, groups)),
                    _ => None,
                },
            )
            .collect()
    }

    fn check(device: &Device) -> Result<()> {
        let words = device.tensor(&vec![1; ROWS]);
        let dispatches = device.tensor(&[3, 1, 1]);
        let width = device.workgroup() as usize;
        let ((), trace) = Trace::of(device, || {
            churned(device, &words, Tiling::items(ROWS));
            let counted = Tiling::over(ROWS, width as u32).indirect(&dispatches, 0);
            device.within(
                Scope::Round,
                || "round 1".to_string(),
                || churned(device, &words, counted),
            );
            device.sync().expect("the launches run");
            std::thread::sleep(PAUSE);
            churned(
                device,
                &words,
                Tiling::over(width, width as u32).sharing(ROWS),
            );
        })?;
        let launches = launches(&trace);
        println!("{}: {:#?}", device.name, trace);
        assert_eq!(trace.traced.lost, 0);
        assert!(
            trace
                .traced
                .queue
                .iter()
                .any(|call| call.operation == QueueOperation::Submit)
        );
        assert_eq!(
            launches
                .iter()
                .map(|&(rows, _, groups)| (rows, groups as usize))
                .collect::<Vec<_>>(),
            [(Some(ROWS), ROWS / width), (None, 3), (Some(ROWS), 1)]
        );
        let spans = launches
            .iter()
            .map(|&(_, span, _)| span)
            .collect::<Vec<_>>();
        assert!(spans.iter().all(|span| span.nanoseconds() > 0));
        assert!(spans.is_sorted_by_key(|span| span.began));
        let paused = spans[2].began.nanoseconds() - spans[1].ended.nanoseconds();
        assert!(paused >= PAUSE.as_nanos() as i64);
        assert!(trace.clock.doubt() < 2_000_000);
        let built = trace.traced.compilations.iter();
        assert!(
            built
                .filter(|made| made.effort == Effort::Building)
                .all(|made| made.tag != Tag::NONE)
        );
        Ok(())
    }

    #[test]
    fn a_trace_times_each_launch_and_the_pause_between_them_on_gpu() -> Result<()> {
        check(&testing::device(64)?)
    }

    #[test]
    fn a_trace_reads_the_same_through_wgpu_on_gpu() -> Result<()> {
        check(&Device::portable(64)?)
    }
}
