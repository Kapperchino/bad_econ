use crate::{
    Buffer,
    gift::AtomicWords,
    system::{Group, ResourceTouch, Sharing, StandIns, SystemParam, Unit},
};
use bad_econ_compute::system::{AsBufferArg, BoundArgument};
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct Counters {
    words: AtomicWords,
}

#[cube]
impl Counters {
    fn increase(&self, slot: u32, count: u32) {
        let old = self.words[slot as usize].fetch_add(count);
        if count > u32::MAX - old {
            self.words[(slot + 1) as usize].fetch_add(1u32);
        }
    }
}

const NAME: &str = "query/selectivity";

#[derive(CubeType)]
pub struct Selectivity {
    counters: ComptimeOption<Counters>,
}

impl Selectivity {
    pub(crate) fn argument(words: &Buffer) -> BoundArgument {
        BoundArgument::new::<Counters>(
            NAME,
            CountersLaunch {
                words: words.buffer_arg(),
            },
        )
    }
}

impl SystemParam for Selectivity {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch {
            bindings: 1,
            ..ResourceTouch::standing(NAME, Sharing::Commute)
        }]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        SelectivityExpand {
            counters: match unit.arguments.find::<Counters>(NAME) {
                Some(counters) => ComptimeOptionExpand::Some(counters.clone()),
                None => ComptimeOptionExpand::None,
            },
        }
    }
}

#[cube]
impl Selectivity {
    pub fn report(&self, group: &Group, visited: u32, accepted: u32) {
        #[comptime]
        match &self.counters {
            ComptimeOption::Some(counters) => {
                let kept = group.sum(accepted);
                if group.leader() {
                    counters.increase(0u32, visited);
                    counters.increase(2u32, kept);
                }
            }
            ComptimeOption::None => {}
        }
    }
}
