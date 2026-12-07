use super::bits::{pack_pair, pair_high, pair_low};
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
pub(in crate::simulation) fn sort_pairs(keys: &mut Shared<[u64]>, length: u32, members: &Members) {
    let hardware = comptime::hardware_properties().comptime();
    let shuffle = comptime!(
        cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && hardware.plane_size_min == 32
            && hardware.plane_size_max == 32
    );
    let mut width = 2u32;
    if comptime!(shuffle) {
        let mut i = members.unit;
        while i < length {
            let mut key = keys[i as usize];
            let mut span = 2u32;
            while span <= min(32, length) {
                key = merge_lanes(key, i, span, span / 2);
                span *= 2;
            }
            keys[i as usize] = key;
            i += members.width;
        }
        sync_cube();
        width = 64;
    }
    while width <= length {
        let mut step = width / 2;
        while step >= comptime!(if shuffle { 32u32 } else { 1u32 }) {
            let mut pair = members.unit;
            while pair < length / 2 {
                let left = 2 * pair - (pair & (step - 1));
                let right = left + step;
                let a = keys[left as usize];
                let b = keys[right as usize];
                let ascending = left & width == 0;
                keys[left as usize] = select(ascending, min(a, b), max(a, b));
                keys[right as usize] = select(ascending, max(a, b), min(a, b));
                pair += members.width;
            }
            sync_cube();
            step /= 2;
        }
        if comptime!(shuffle) {
            let mut i = members.unit;
            while i < length {
                keys[i as usize] = merge_lanes(keys[i as usize], i, width, 16);
                i += members.width;
            }
            sync_cube();
        }
        width *= 2;
    }
}

#[cube]
fn merge_lanes(key: u64, lane: u32, width: u32, stride: u32) -> u64 {
    let mut key = key;
    let mut step = stride;
    while step > 0 {
        let high = plane_shuffle_xor(pair_high(key), step);
        let low = plane_shuffle_xor(pair_low(key), step);
        let other = pack_pair(high, low);
        let lower = (lane & width == 0) == (lane & step == 0);
        key = select(lower, min(key, other), max(key, other));
        step /= 2;
    }
    key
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
