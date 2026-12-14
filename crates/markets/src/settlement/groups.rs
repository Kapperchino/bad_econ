#![allow(
    clippy::needless_borrow,
    reason = "cubecl expands a &mut field argument through into(), which cannot move the reference"
)]
use super::super::*;
use super::batch::record_evidence;

#[derive(CubeType)]
pub struct GroupedOrders<'a> {
    proposals: &'a mut Words,
    scratch: &'a mut Words,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> GroupedOrders<'a> {
    pub fn new(
        proposals: &'a mut Words,
        scratch: &'a mut Words,
        parameters: &'a EconomyParameters,
    ) -> Self {
        GroupedOrders::<'a> {
            proposals,
            scratch,
            parameters,
        }
    }

    pub fn execute_range(&mut self, control: &mut [u32], economy: &mut EconomyView<'_>, id: u32) {
        let completed = self.execute_job(control, economy, id);
        if id < self.parameters.count {
            record_evidence(&mut self.scratch, self.parameters.count, id, completed);
        }
    }

    fn execute_job(&mut self, control: &mut [u32], economy: &mut EconomyView<'_>, id: u32) -> u32 {
        let parameters = self.parameters;
        let count = parameters.count;
        let active_count = orders::active(&*control);
        let mut completed = 0u32;
        let mut invocation = active_count;
        if id < control[RANGE_SLOTS_WORD] {
            invocation = self
                .scratch
                .get(scratch_slot(ScratchRegion::RangeStarts, count, id));
        }
        let id = invocation;
        if id < active_count {
            let sorted = SortedOrders::of(parameters);
            let key = self.scratch.get(sorted.peer(id));
            let mut first = id == 0;
            if id > 0 {
                first = self.scratch.get(sorted.peer(id - 1)) != key;
            }
            if first {
                let low = id;
                let mut cursor = low;
                let mut active = true;
                let mut peer = EmployerBalances::new(economy, key);
                while cursor < active_count && active {
                    active = self.scratch.get(sorted.peer(cursor)) == key;
                    if active {
                        let actor = self.scratch.get(sorted.buyer(cursor));
                        let prior = KernelEventStatus::load(
                            &*self.scratch,
                            scratch_slot(ScratchRegion::Statuses, count, actor),
                        );
                        let status = peer.offer(
                            economy,
                            &mut self.proposals,
                            control,
                            PeerOffer {
                                actor,
                                peer: key,
                                status: prior,
                            },
                        );
                        status.store(
                            &mut self.scratch,
                            scratch_slot(ScratchRegion::Statuses, count, actor),
                        );
                        cursor += 1;
                    }
                }
                completed = cursor - low;
                peer.store(economy, key);
            }
        }
        completed
    }
}
