use super::graph::{ReplayDispatch, ReplayTask};
use super::trace::Trace;
use crate::WgpuResource;
use bad_econ_schedule::{Level, Levels, Touch};
use bad_econ_timing::{Log, QueueOperation};
use core::iter;
use std::collections::HashSet;
use wgpu::{BufferTransition, BufferUses, CommandEncoder, ComputePass, ComputePassDescriptor};

#[derive(Debug)]
struct PendingTask {
    level: Level,
    task: ReplayTask,
}

#[derive(Debug, Default)]
pub(crate) struct PendingTasks {
    levels: Levels,
    tasks: Vec<PendingTask>,
}

impl PendingTasks {
    pub(crate) fn push(&mut self, task: ReplayTask, touches: &[Touch]) {
        let level = self.levels.place(touches);
        self.tasks.push(PendingTask { level, task });
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub(crate) fn encode(&mut self, pass: &mut ComputePass<'_>) {
        self.encode_levels(|level| encode_level(pass, level));
    }

    /// Encodes each level in a pass of its own, since only a whole pass can be
    /// timed.
    pub(crate) fn encode_traced(&mut self, encoder: &mut CommandEncoder, trace: &mut Trace) {
        self.encode_levels(|level| {
            let launches = level.iter().map(|PendingTask { task, .. }| (task.tag, &task.dispatch));
            let timestamp_writes = trace.pass(encoder, launches);
            let mut pass = encoder
                .begin_compute_pass(&ComputePassDescriptor {
                    label: None,
                    timestamp_writes,
                })
                .forget_lifetime();
            encode_level(&mut pass, level);
        });
    }

    fn encode_levels(&mut self, encode: impl FnMut(&[PendingTask])) {
        self.levels.clear();
        self.tasks.sort_by_key(|pending| pending.level);
        self.tasks
            .chunk_by(|pending, next| pending.level == next.level)
            .for_each(encode);
        self.tasks.clear();
    }
}

fn encode_level(pass: &mut ComputePass<'_>, level: &[PendingTask]) {
    let resources = level.iter().flat_map(|pending| &pending.task.transitions);
    let mut known = HashSet::new();
    await_writes(
        pass,
        resources.filter(|resource| known.insert(&resource.buffer)),
    );
    level.iter().for_each(|pending| {
        let task = &pending.task;
        pass.set_pipeline(&task.pipeline);
        if let Some(bind_group) = &task.bind_group {
            pass.set_bind_group(0, bind_group, &[]);
        }
        if let Some(immediates) = &task.immediates {
            pass.set_immediates(0, bytemuck::cast_slice(immediates));
        }
        match &task.dispatch {
            ReplayDispatch::Static(x, y, z) => pass.dispatch_workgroups(*x, *y, *z),
            ReplayDispatch::Dynamic(count) => {
                pass.dispatch_workgroups_indirect(&count.buffer, count.offset);
                let addressed = !task.transitions.is_empty();
                await_writes(pass, addressed.then_some(count).into_iter());
            }
        }
    });
}

fn await_writes<'a>(pass: &mut ComputePass<'_>, resources: impl Iterator<Item = &'a WgpuResource>) {
    let mut transitions = resources
        .map(|resource| BufferTransition {
            buffer: &resource.buffer,
            state: BufferUses::STORAGE_READ_WRITE,
        })
        .peekable();
    if transitions.peek().is_some() {
        Log::queue(QueueOperation::Barrier, || {
            pass.transition_resources(transitions, iter::empty());
        });
    }
}
