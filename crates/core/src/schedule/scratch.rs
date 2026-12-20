use super::{Cadence, Driver, TransientSource};
use crate::{
    memory::{Lifetime, Placement, place},
    system::ConfigId,
};
use anyhow::{Result, anyhow};
use bad_econ_compute::system::{BoundArgument, ResourceTouch, Sharing};
use burn_wgpu::CubeTensor;
use std::{
    collections::BTreeMap,
    sync::{Mutex, MutexGuard},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Running {
    pub cadence: Cadence,
    pub gate: Option<usize>,
}

pub(super) struct ScratchUse {
    pub touches: Vec<ResourceTouch>,
    pub running: Running,
}

struct Planned {
    lifetime: Lifetime,
    slot: usize,
}

pub(super) struct Scratch<C> {
    sources: BTreeMap<ConfigId, TransientSource<C>>,
    planned: BTreeMap<ConfigId, Planned>,
    buffers: Mutex<BTreeMap<usize, CubeTensor>>,
}

impl<C> Scratch<C> {
    pub fn plan(
        sources: BTreeMap<ConfigId, TransientSource<C>>,
        steps: &[ScratchUse],
    ) -> Result<Self> {
        let lifetimes = sources
            .iter()
            .map(|(&config, source)| {
                let uses = steps.iter().enumerate().flat_map(|(at, step)| {
                    step.touches
                        .iter()
                        .filter(|touch| touch.id == source.resource)
                        .map(move |touch| (at, touch.sharing, step.running))
                });
                let first = uses.clone().next();
                let stranded = uses
                    .clone()
                    .find(|(_, _, running)| first.is_some_and(|(_, _, opened)| opened != *running));
                match (first, stranded) {
                    (Some(_), Some((at, ..))) => Err(anyhow!(
                        "step {} of the day uses the transient {} on days its writer may not run",
                        at + 1,
                        source.resource
                    )),
                    (Some((at, Sharing::Read, _)), None) => Err(anyhow!(
                        "step {} of the day reads the transient {} before anything writes it",
                        at + 1,
                        source.resource
                    )),
                    _ => Ok((
                        config,
                        uses.fold(Lifetime::UNUSED, |lifetime, (at, ..)| lifetime.touched(at)),
                    )),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let spans = lifetimes
            .iter()
            .map(|(_, lifetime)| *lifetime)
            .collect::<Vec<_>>();
        let Placement { buffers, .. } = place(&spans, &vec![1; spans.len()]);
        Ok(Self {
            planned: lifetimes
                .into_iter()
                .zip(buffers)
                .map(|((config, lifetime), slot)| (config, Planned { lifetime, slot }))
                .collect(),
            sources,
            buffers: Mutex::default(),
        })
    }

    pub fn holds(&self, config: ConfigId) -> bool {
        self.sources.contains_key(&config)
    }

    pub fn slots(&self) -> usize {
        self.planned
            .values()
            .map(|planned| planned.slot + 1)
            .max()
            .unwrap_or(0)
    }

    fn buffers(&self) -> MutexGuard<'_, BTreeMap<usize, CubeTensor>> {
        self.buffers.lock().expect("schedule scratch")
    }
}

impl<C: Driver> Scratch<C> {
    fn words(&self, slot: usize, context: &C) -> usize {
        self.planned
            .iter()
            .filter(|(_, planned)| planned.slot == slot)
            .map(|(config, _)| (self.sources[config].words)(context))
            .max()
            .unwrap_or(0)
            .max(1)
    }

    fn opened(&self, slot: usize, context: &C) -> CubeTensor {
        let words = self.words(slot, context);
        let mut buffers = self.buffers();
        let held = buffers
            .remove(&slot)
            .filter(|buffer| buffer.meta.num_elements() >= words);
        let buffer = held.unwrap_or_else(|| context.world().device.empty(words));
        context.world().device.clear(&buffer);
        buffers.insert(slot, buffer.clone());
        buffer
    }

    pub fn argument(&self, config: ConfigId, step: usize, context: &C) -> BoundArgument {
        let Planned { lifetime, slot } = self.planned[&config];
        let buffer = match step == lifetime.first {
            true => self.opened(slot, context),
            false => self.buffers()[&slot].clone(),
        };
        (self.sources[&config].bind)(&buffer)
    }
}
