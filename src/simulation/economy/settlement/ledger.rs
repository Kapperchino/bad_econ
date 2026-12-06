use crate::ledger::{Bundle, Decision, MAX_LEGS, OrderedEvents};
use crate::simulation::{
    Device, Trace, decode,
    economy::parameters::SchedulerParameters,
    encode,
    gpu::control::ControlWords,
    parallel::sort::MergePasses,
    scheduler::{SchedulerStage, Tally},
    storage::{
        buffers::SchedulerBuffers,
        flags::{CONTROL_WORDS, ControlLayout, DependencyShape, EventStatus, SchedulerControl},
        layout::*,
    },
};
use anyhow::{Context, Result, anyhow};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;

#[derive(Default)]
pub(in crate::simulation) struct Execution {
    pub(in crate::simulation) decisions: Vec<Decision>,
    pub(in crate::simulation) depth: usize,
    #[cfg_attr(not(test), expect(dead_code))]
    pub(in crate::simulation) events: usize,
    #[cfg_attr(not(test), expect(dead_code))]
    pub(in crate::simulation) status_start: usize,
}

fn read_counters(device: &Device, control: &CubeTensor) -> Result<SchedulerControl> {
    let counters = ControlWords::record(device, control)?.scheduler()?;
    counters.faults.into_result()?;
    Ok(counters)
}

#[derive(Clone, Copy, Default)]
struct Frontier {
    depth: usize,
    events: usize,
    status_offset: usize,
}

enum FrontierRun {
    Pending(Frontier),
    Settled(Frontier),
}

struct SchedulerLaunch<'a> {
    device: &'a Device,
    buffers: &'a SchedulerBuffers<'a>,
    count: usize,
    parameters: SchedulerParameters,
}

impl SchedulerLaunch<'_> {
    fn launch(&self, stage: SchedulerStage, size: usize, parameters: SchedulerParameters) {
        self.buffers.schedule(self.device, stage, size, parameters);
    }

    fn counters(&self) -> Result<SchedulerControl> {
        read_counters(self.device, self.buffers.control)
    }

    fn tally(&self, tally: Tally) -> Result<SchedulerControl> {
        self.launch(
            SchedulerStage::Fold(tally),
            self.device.workgroup as usize,
            self.parameters,
        );
        self.counters()
    }

    fn advance(&self, frontier: Frontier) -> Result<FrontierRun> {
        self.launch(
            SchedulerStage::Frontier,
            self.count,
            SchedulerParameters {
                status_offset: frontier.status_offset as u32,
                ..self.parameters
            },
        );
        let next = Frontier {
            depth: frontier.depth + 1,
            events: frontier.events,
            status_offset: self.count - frontier.status_offset,
        };
        let counters = self.tally(Tally::Frontier)?;
        let reached = Frontier {
            events: counters.completed,
            ..next
        };
        match (reached.depth <= self.count, counters.progress) {
            (false, _) => Err(anyhow!("stalled dependency graph")),
            (true, 0) => Ok(FrontierRun::Settled(reached)),
            (true, _) => Ok(FrontierRun::Pending(reached)),
        }
    }

    fn frontiers(&self) -> Result<Frontier> {
        let mut run = FrontierRun::Pending(Frontier::default());
        while let FrontierRun::Pending(frontier) = run {
            run = self.advance(frontier)?;
        }
        Ok(match run {
            FrontierRun::Pending(frontier) | FrontierRun::Settled(frontier) => frontier,
        })
    }

    fn chains(&self) -> Result<Frontier> {
        self.launch(SchedulerStage::Chains, self.count, self.parameters);
        let counters = self.tally(Tally::Chains)?;
        Ok(Frontier {
            depth: counters.progress,
            events: counters.completed,
            status_offset: 0,
        })
    }
}

pub(in crate::simulation) fn execute(
    device: &Device,
    buffers: SchedulerBuffers<'_>,
    count: usize,
    trace: Trace,
) -> Result<Execution> {
    match count {
        0 => Ok(Execution::default()),
        _ => schedule(device, &buffers, count, trace),
    }
}

fn schedule(
    device: &Device,
    buffers: &SchedulerBuffers<'_>,
    count: usize,
    trace: Trace,
) -> Result<Execution> {
    let total = count * MAX_LEGS;
    let scheduler = SchedulerLaunch {
        device,
        buffers,
        count,
        parameters: SchedulerParameters {
            count: count as u32,
            ..Default::default()
        },
    };
    let parameters = scheduler.parameters;
    scheduler.launch(
        SchedulerStage::Initialize,
        total.max(CONTROL_WORDS),
        parameters,
    );
    let passes = MergePasses::new(1, total, 0, total);
    passes.for_each(|pass| {
        scheduler.launch(
            SchedulerStage::Merge,
            total,
            SchedulerParameters {
                width: pass.width as u32,
                source: pass.source as u32,
                ..parameters
            },
        )
    });
    scheduler.launch(
        SchedulerStage::Dependencies,
        total,
        SchedulerParameters {
            source: passes.output() as u32,
            ..parameters
        },
    );
    scheduler.launch(SchedulerStage::CheckChains, count, parameters);
    let frontier = match scheduler.counters()?.shape() {
        DependencyShape::Chains => scheduler.chains()?,
        DependencyShape::Frontiers => scheduler.frontiers()?,
    };
    let status_start = total * ScratchLayout::STATUSES + frontier.status_offset;
    let run = Execution {
        decisions: Vec::new(),
        depth: frontier.depth,
        events: frontier.events,
        status_start,
    };
    match trace {
        Trace::Record => {
            let decisions = device
                .read_range(buffers.scratch, status_start, count)?
                .into_iter()
                .map(|code| EventStatus::try_from(code)?.decision())
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            Ok(Execution {
                events: decisions.len(),
                decisions,
                ..run
            })
        }
        Trace::Discard => Ok(run),
    }
}

pub struct LedgerResult {
    pub state: Vec<u64>,
    pub decisions: Vec<Decision>,
    pub frontier_depth: usize,
}
struct CheckedBundles<'a>(&'a [Bundle]);

impl<'a> CheckedBundles<'a> {
    fn new(balances: &[u64], bundles: &'a [Bundle]) -> Result<Self> {
        OrderedEvents::new(bundles)?;
        bundles
            .iter()
            .flat_map(Bundle::legs)
            .all(|leg| (leg.coordinate.0 as usize) < balances.len())
            .then_some(Self(bundles))
            .context("invalid ledger coordinate")
    }
}

pub fn ledger(device: &Device, balances: &[u64], bundles: &[Bundle]) -> Result<LedgerResult> {
    let CheckedBundles(bundles) = CheckedBundles::new(balances, bundles)?;
    let state = device.tensor(bytemuck::cast_slice(&encode(balances)));
    let events = device.tensor(bytemuck::cast_slice(
        &bundles.iter().map(Bundle::encoded_legs).collect::<Vec<_>>(),
    ));
    let scratch =
        device.empty((bundles.len() * ScratchLayout::WORDS_PER_EVENT).max(MIN_BUFFER_WORDS));
    let links = device.empty((bundles.len() * LinkLayout::WORDS_PER_EVENT).max(MIN_BUFFER_WORDS));
    let control = device.tensor(bytemuck::cast_slice(&[ControlLayout::zeroed()]));
    let result = execute(
        device,
        SchedulerBuffers {
            state: &state,
            events: &events,
            scratch: &scratch,
            control: &control,
            links: &links,
        },
        bundles.len(),
        Trace::Record,
    )?;
    let mut recorded = result.decisions.into_iter();
    let decisions = bundles
        .iter()
        .map(|bundle| {
            bundle.legs().first().map_or(Ok(Decision::Accepted), |_| {
                recorded.next().context("missing ledger decision")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(LedgerResult {
        state: decode(&device.read(&state)?),
        decisions,
        frontier_depth: result.depth,
    })
}
