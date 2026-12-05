use super::search::{SortedProbe, SortedProbeExpand};
use crate::simulation::system::Members;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simulation) struct MergePass {
    pub width: usize,
    pub source: usize,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::simulation) struct MergePasses {
    width: usize,
    limit: usize,
    source: usize,
    span: usize,
}

impl MergePasses {
    pub(in crate::simulation) fn new(
        width: usize,
        limit: usize,
        source: usize,
        span: usize,
    ) -> Self {
        Self {
            width,
            limit,
            source,
            span,
        }
    }

    pub(in crate::simulation) fn output(self) -> usize {
        self.fold(self.source, |_, pass| self.span - pass.source)
    }
}

impl Iterator for MergePasses {
    type Item = MergePass;

    fn next(&mut self) -> Option<MergePass> {
        (self.width < self.limit).then(|| {
            let pass = MergePass {
                width: self.width,
                source: self.source,
            };
            self.width *= 2;
            self.source = self.span - self.source;
            pass
        })
    }
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct MergeRun {
    pub base: u32,
    pub start: u32,
    pub stop: u32,
    pub own: u32,
    pub first: bool,
}

#[cube]
impl MergeRun {
    pub(in crate::simulation) fn new(id: u32, width: u32, count: u32) -> MergeRun {
        let base = id / (width * 2) * width * 2;
        let middle = min(base + width, count);
        let end = min(base + width * 2, count);
        let first = id < middle;
        MergeRun {
            base,
            start: select(first, middle, base),
            stop: select(first, end, middle),
            own: id - select(first, base, middle),
            first,
        }
    }

    pub(in crate::simulation) fn target(&self, low: u32) -> u32 {
        self.base + self.own + low - self.start
    }
}

#[cube]
pub(in crate::simulation) fn branching_partition_point<P: SortedProbe>(
    probe: &P,
    start: u32,
    end: u32,
) -> u32 {
    let mut low = start;
    let mut high = end;
    while low < high {
        let middle = low + (high - low) / 2;
        if probe.precedes(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

#[cube]
pub(in crate::simulation) trait BitonicStep: CubeType {
    fn exchange(&mut self, width: u32, stride: u32, members: &Members);
}

#[cube]
pub(in crate::simulation) fn bitonic_network<S: BitonicStep>(
    step: &mut S,
    extent: u32,
    members: &Members,
) {
    let mut width = 2u32;
    while width <= extent {
        let mut stride = width / 2;
        while stride > 0 {
            step.exchange(width, stride, members);
            sync_cube();
            stride /= 2;
        }
        width *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_passes_alternate_sources_until_the_width_covers_the_limit() {
        let passes = MergePasses::new(1, 6, 0, 6);
        assert_eq!(
            passes.collect::<Vec<_>>(),
            [
                MergePass {
                    width: 1,
                    source: 0
                },
                MergePass {
                    width: 2,
                    source: 6
                },
                MergePass {
                    width: 4,
                    source: 0
                },
            ]
        );
        assert_eq!(passes.output(), 6);
        assert_eq!(MergePasses::new(8, 8, 3, 10).output(), 3);
        assert_eq!(MergePasses::new(2, 8, 3, 10).output(), 3);
    }
}
