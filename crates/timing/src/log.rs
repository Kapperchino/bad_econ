use crate::{Bounds, DeviceSpan, Moment, Span, Tag};
use std::{
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    Launch { groups: u64 },
    Uncounted,
    Write,
    Copy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub tag: Tag,
    pub work: Work,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pass {
    pub span: DeviceSpan,
    pub runs: Vec<Run>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clock {
    Device,
    Host,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub committed: Moment,
    pub finished: Moment,
    pub clock: Clock,
    pub passes: Vec<Pass>,
}

impl Batch {
    pub fn bounds(&self) -> Bounds {
        let host = Span {
            began: self.committed,
            ended: self.finished,
        };
        let seen = match self.clock {
            Clock::Device => Bounds::UNKNOWN,
            Clock::Host => Bounds::EXACT,
        };
        self.passes
            .iter()
            .map(|pass| Bounds::containing(host, pass.span))
            .fold(seen, Bounds::joined)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effort {
    Translating,
    Building,
    Loading,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compilation {
    pub kernel: String,
    pub tag: Tag,
    pub effort: Effort,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueOperation {
    Submit,
    Barrier,
    Flush,
}

impl QueueOperation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Submit => "submit",
            Self::Barrier => "barrier",
            Self::Flush => "flush",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueCall {
    pub operation: QueueOperation,
    pub tag: Tag,
    pub span: Span,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Traced {
    pub lanes: Vec<crate::LaneCount>,
    pub lane_errors: Vec<String>,
    pub queue: Vec<QueueCall>,
    pub batches: Vec<Batch>,
    pub compilations: Vec<Compilation>,
    pub lost: usize,
}

#[derive(Default)]
struct State {
    selected: std::collections::BTreeSet<Tag>,
    traced: Traced,
    awaited: usize,
}

#[derive(Default)]
pub struct Log {
    targets: Option<Arc<[String]>>,
    state: Mutex<State>,
    settled: Condvar,
}

static LISTENING: AtomicBool = AtomicBool::new(false);
static CURRENT: Mutex<Option<Arc<Log>>> = Mutex::new(None);

fn current() -> MutexGuard<'static, Option<Arc<Log>>> {
    CURRENT.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Log {
    pub fn mark_launch(system: &str) {
        if let Some(log) = Self::current()
            && log
                .targets
                .as_ref()
                .is_some_and(|names| names.iter().any(|name| name == system))
        {
            log.state().selected.insert(Tag::current());
        }
    }

    pub fn probes(&self, tag: Tag) -> bool {
        self.targets.is_some() && self.state().selected.contains(&tag)
    }

    pub fn record_lanes(&self, counts: Result<Vec<crate::LaneCount>, String>) {
        match counts {
            Ok(counters) => self.state().traced.lanes.extend(counters),
            Err(error) => self.state().traced.lane_errors.push(error),
        }
    }

    pub fn queue<T>(operation: QueueOperation, work: impl FnOnce() -> T) -> T {
        match Self::current() {
            None => work(),
            Some(log) => {
                let tag = Tag::current();
                let began = Moment::now();
                let result = work();
                let ended = Moment::now();
                log.state().traced.queue.push(QueueCall {
                    operation,
                    tag,
                    span: Span { began, ended },
                });
                result
            }
        }
    }

    pub fn current() -> Option<Arc<Self>> {
        match LISTENING.load(Ordering::Relaxed) {
            true => current().clone(),
            false => None,
        }
    }

    pub fn compiling<T>(
        kernel: &str,
        work: impl FnOnce() -> T,
        effort: impl FnOnce(&T) -> Option<Effort>,
    ) -> T {
        match Self::current() {
            None => work(),
            Some(log) => {
                let began = Moment::now();
                let outcome = work();
                let ended = Moment::now();
                let compilation = effort(&outcome).map(|effort| Compilation {
                    kernel: kernel.to_string(),
                    tag: Tag::current(),
                    effort,
                    span: Span { began, ended },
                });
                log.state().traced.compilations.extend(compilation);
                outcome
            }
        }
    }

    pub fn expect(self: &Arc<Self>) -> Ticket {
        self.state().awaited += 1;
        Ticket {
            log: self.clone(),
            batch: None,
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn settle(&self, batch: Option<Batch>) {
        let mut state = self.state();
        state.awaited -= 1;
        match batch {
            Some(batch) => state.traced.batches.push(batch),
            None => state.traced.lost += 1,
        }
        self.settled.notify_all();
    }

    pub(crate) fn take(&self, patience: Duration) -> Traced {
        let (mut state, _) = self
            .settled
            .wait_timeout_while(self.state(), patience, |state| state.awaited > 0)
            .unwrap_or_else(PoisonError::into_inner);
        let mut traced = std::mem::take(&mut state.traced);
        traced.lost += state.awaited;
        traced.batches.sort_by_key(|batch| batch.committed);
        traced.queue.sort_by_key(|call| call.span);
        traced.compilations.sort_by_key(|made| made.span);
        traced
    }
}

pub struct Ticket {
    log: Arc<Log>,
    batch: Option<Batch>,
}

impl Ticket {
    pub fn settle(mut self, batch: Batch) {
        self.batch = Some(batch);
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.log.settle(self.batch.take());
    }
}

pub struct Listening {
    log: Arc<Log>,
}

impl Listening {
    pub fn open() -> Option<Self> {
        let mut current = current();
        match current.is_some() {
            true => None,
            false => {
                let log = Arc::new(Log {
                    targets: crate::LaneCapture::targets(),
                    ..Log::default()
                });
                *current = Some(log.clone());
                LISTENING.store(true, Ordering::Relaxed);
                Some(Self { log })
            }
        }
    }

    pub fn close(self, patience: Duration) -> Traced {
        LISTENING.store(false, Ordering::Relaxed);
        self.log.take(patience)
    }
}

impl Drop for Listening {
    fn drop(&mut self) {
        LISTENING.store(false, Ordering::Relaxed);
        *current() = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(committed: i64) -> Batch {
        Batch {
            committed: Moment::at(committed),
            finished: Moment::at(committed + 10),
            clock: Clock::Device,
            passes: Vec::new(),
        }
    }

    #[test]
    fn one_listener_gathers_what_the_backends_report() {
        assert!(Log::current().is_none());
        let listening = Listening::open().expect("nobody listens yet");
        assert!(Listening::open().is_none());
        let log = Log::current().expect("the log is open");
        let (late, early, lost) = (log.expect(), log.expect(), log.expect());
        late.settle(batch(20));
        early.settle(batch(0));
        drop(lost);
        let compiled = |effort| Tag::at(4).within(|| Log::compiling("sow", || 7, |_| effort));
        let made = [Some(Effort::Building), None].map(compiled);
        let traced = listening.close(Duration::from_secs(1));
        assert_eq!(made, [7, 7]);
        assert_eq!(traced.batches, [batch(0), batch(20)]);
        assert_eq!(traced.lost, 1);
        assert_eq!(traced.compilations.len(), 1);
        assert_eq!(traced.compilations[0].tag, Tag::at(4));
        assert!(Log::current().is_none());

        let listening = Listening::open().expect("the last listener left");
        let log = Log::current().expect("the log is open");
        let _unsettled = log.expect();
        assert_eq!(listening.close(Duration::ZERO).lost, 1);
    }
}
