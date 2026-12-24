use crate::{Batch, Clock, DeviceSpan, Log, Moment, Pass, Run, Tag, Ticket, Work};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    Passes,
    Whole,
}

#[derive(Clone, Copy)]
enum Doing {
    Launch([u32; 3]),
    CountedLaunch(usize),
    Write,
    Copy,
}

impl Doing {
    fn done(self, counts: &[[u32; 3]]) -> Work {
        let launch = |groups: [u32; 3]| Work::Launch {
            groups: groups.into_iter().map(u64::from).product(),
        };
        match self {
            Self::Launch(groups) => launch(groups),
            Self::CountedLaunch(slot) => counts.get(slot).copied().map_or(Work::Uncounted, launch),
            Self::Write => Work::Write,
            Self::Copy => Work::Copy,
        }
    }
}

struct Planned {
    tag: Tag,
    doing: Doing,
}

pub struct Ran<'a> {
    pub committed: Moment,
    pub finished: Moment,
    pub clock: Clock,
    pub spans: &'a [Option<DeviceSpan>],
    pub counts: &'a [[u32; 3]],
}

pub struct Plan {
    ticket: Ticket,
    room: usize,
    passes: Vec<Vec<Planned>>,
    counted: usize,
}

impl Plan {
    pub const PASSES: usize = 1024;
    pub const COUNTS: usize = 1024;

    pub fn open(log: &Arc<Log>, detail: Detail) -> Self {
        Self {
            ticket: log.expect(),
            room: match detail {
                Detail::Passes => Self::PASSES,
                Detail::Whole => 1,
            },
            passes: Vec::new(),
            counted: 0,
        }
    }

    pub fn has_room(&self) -> bool {
        self.passes.len() < self.room
    }

    pub fn passes(&self) -> usize {
        self.passes.len()
    }

    pub fn counted(&self) -> usize {
        self.counted.min(Self::COUNTS)
    }

    pub fn pass(&mut self) -> Option<usize> {
        let slot = self.passes.len();
        self.has_room().then(|| {
            self.passes.push(Vec::new());
            slot
        })
    }

    pub fn launch(&mut self, tag: Tag, groups: [u32; 3]) {
        self.add(tag, Doing::Launch(groups));
    }

    pub fn counted_launch(&mut self, tag: Tag) -> Option<usize> {
        let slot = self.counted;
        self.counted += 1;
        self.add(tag, Doing::CountedLaunch(slot));
        (slot < Self::COUNTS).then_some(slot)
    }

    pub fn write(&mut self, tag: Tag) {
        self.add(tag, Doing::Write);
    }

    pub fn copy(&mut self, tag: Tag) {
        self.add(tag, Doing::Copy);
    }

    fn add(&mut self, tag: Tag, doing: Doing) {
        self.passes
            .last_mut()
            .into_iter()
            .for_each(|pass| pass.push(Planned { tag, doing }));
    }

    pub fn settle(self, ran: Ran) {
        let passes = self
            .passes
            .into_iter()
            .zip(ran.spans)
            .filter_map(|(runs, span)| {
                span.map(|span| Pass {
                    span,
                    runs: runs
                        .into_iter()
                        .map(|Planned { tag, doing }| Run {
                            tag,
                            work: doing.done(ran.counts),
                        })
                        .collect(),
                })
            })
            .collect();
        self.ticket.settle(Batch {
            committed: ran.committed,
            finished: ran.finished,
            clock: ran.clock,
            passes,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn span(began: i64) -> Option<DeviceSpan> {
        Some(DeviceSpan {
            began,
            ended: began + 5,
        })
    }

    fn settled(plan: Plan, spans: &[Option<DeviceSpan>], counts: &[[u32; 3]]) {
        plan.settle(Ran {
            committed: Moment::at(0),
            finished: Moment::at(100),
            clock: Clock::Device,
            spans,
            counts,
        });
    }

    fn launched(tag: usize, groups: u64) -> Run {
        Run {
            tag: Tag::at(tag),
            work: Work::Launch { groups },
        }
    }

    #[test]
    fn a_batch_reports_the_groups_the_gpu_counted() {
        let log = Arc::new(Log::default());
        let mut plan = Plan::open(&log, Detail::Passes);
        assert_eq!(plan.pass(), Some(0));
        plan.launch(Tag::at(1), [4, 2, 1]);
        assert_eq!(plan.counted_launch(Tag::at(2)), Some(0));
        assert_eq!(plan.pass(), Some(1));
        plan.write(Tag::at(3));
        assert_eq!(plan.pass(), Some(2));
        settled(plan, &[span(10), span(20), None], &[[7, 1, 1]]);
        let traced = log.take(Duration::ZERO);
        let [batch] = traced.batches.as_slice() else {
            panic!("one batch settled")
        };
        let runs = batch.passes.iter().map(|pass| pass.runs.clone());
        let write = Run {
            tag: Tag::at(3),
            work: Work::Write,
        };
        assert_eq!(
            runs.collect::<Vec<_>>(),
            [vec![launched(1, 8), launched(2, 7)], vec![write]]
        );
        assert_eq!(traced.lost, 0);
    }

    #[test]
    fn a_batch_timed_as_a_whole_keeps_everything_in_one_pass() {
        let log = Arc::new(Log::default());
        let mut plan = Plan::open(&log, Detail::Whole);
        assert_eq!([plan.pass(), plan.pass()], [Some(0), None]);
        plan.launch(Tag::at(1), [1, 1, 1]);
        plan.copy(Tag::at(2));
        settled(plan, &[span(10)], &[]);
        let traced = log.take(Duration::ZERO);
        assert_eq!(traced.batches[0].passes[0].runs.len(), 2);
    }

    #[test]
    fn a_plan_that_never_ran_counts_as_lost() {
        let log = Arc::new(Log::default());
        drop(Plan::open(&log, Detail::Passes));
        assert_eq!(log.take(Duration::ZERO).lost, 1);
    }
}
