use super::tables::*;
use anyhow::Result;
use bad_econ_compute::{
    storage::{layout::TICK_WORDS, tiles::Words, words::*},
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use bad_econ_core::{
    fault::{ArithmeticOverflow, FaultId, Faults, FaultsLaunch},
    operator::{Operator, OperatorRun, Posting, prefix_words, tick_prefix},
    pipeline::Pipeline,
    schedule::StageAccess,
    stream::{Counts, Emit, RecordLoad, StreamStore},
    system,
    table::{ColumnMarker, Ref, TableName},
};
use bad_econ_domain::finance::Consent;
use bad_econ_world::tables::{Actors, actor};
use cubecl::prelude::*;

#[system(over = Claimant)]
#[access(reads(household, target, consent, Actor::cash), writes(granted))]
pub fn request_support(mut row: ClaimantRow, actors: Actors, mut requests: Emit<SupportRequest>) {
    let household = row.household();
    let need = positive(row.target(), actors.at(household.target()).cash());
    row.set_granted(zero());
    if row.consent().is(Consent::Granted) && !equal(need, zero()) {
        requests.emit(SupportRequest {
            claimant: row.own(),
            household,
            need,
        });
    }
}

#[derive(CubeType, CubeLaunch)]
struct NeedInput {
    requests: Words,
    counts: Words,
    needs: Words,
    count_word: u32,
    capacity: u32,
}

#[system(threads)]
fn list_needs(input: Config<NeedInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    if item < input.capacity {
        let mut need = zero();
        if item < input.counts.get(input.count_word) {
            need = SupportRequest::load(&input.requests, input.capacity, item).need;
        }
        input
            .needs
            .set_amount(item * comptime!(TICK_WORDS as u32), need);
    }
}

#[derive(CubeType, CubeLaunch)]
struct ShareInput {
    requests: Words,
    counts: Words,
    needs: Words,
    treasury: Words,
    flags: Words,
    grants: Words,
    faults: Faults,
    count_word: u32,
    capacity: u32,
    balance: u32,
}

#[cube]
impl ShareInput {
    fn through(&self, item: u32) -> Ticks {
        self.needs.amount(item * comptime!(TICK_WORDS as u32))
    }

    fn before(&self, item: u32) -> Ticks {
        let previous = self.through(max(item, 1) - 1);
        select(item == 0, zero(), previous)
    }
}

#[system(threads)]
fn share_treasury(input: Config<ShareInput>, members: Members) {
    let mut input = input.value;
    let item = members.item;
    let count = input.counts.get(input.count_word);
    if item < count {
        let request = SupportRequest::load(&input.requests, input.capacity, item);
        let total = input.through(count - 1);
        let capacity = minimum(input.treasury.amount(input.balance), total);
        let through = input.through(item);
        let before = input.before(item);
        input.faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            lt(through, before),
        );
        let divisor = maximum(total, ticks(1, 0));
        let amount = minus(
            bounded_product_ratio(capacity, through, divisor),
            bounded_product_ratio(capacity, before, divisor),
        );
        if !equal(amount, zero()) {
            input.flags.set(item, 1);
            SupportGrant::store(
                &mut input.grants,
                input.capacity,
                item,
                SupportGrant {
                    claimant: request.claimant,
                    household: request.household,
                    treasury: Ref::<Treasury>::new(0u32),
                    amount,
                },
            );
        }
    }
}

struct ProRata;

impl Operator<SupportRequest> for ProRata {
    type Output = SupportGrant;

    fn access(&self) -> StageAccess {
        StageAccess::reading([treasury::balance::ID])
    }

    fn run(&self, launch: OperatorRun<'_>, requests: &StreamStore) -> Result<()> {
        let device = &launch.world.device;
        let capacity = requests.capacity;
        let count_word = Counts::count_word(requests.slot) as u32;
        let needs = device.empty(prefix_words(device, capacity));
        let tiling = || Tiling::items(capacity);
        dispatch(
            device,
            list_needs,
            tiling(),
            NeedInputLaunch {
                requests: requests.records().buffer_arg(),
                counts: launch.counts.words.buffer_arg(),
                needs: needs.buffer_arg(),
                count_word,
                capacity: capacity as u32,
            },
        );
        tick_prefix(device, &needs, capacity);
        let held = launch.world.table(Treasury::NAME);
        dispatch(
            device,
            share_treasury,
            tiling(),
            ShareInputLaunch {
                requests: requests.records().buffer_arg(),
                counts: launch.counts.words.buffer_arg(),
                needs: needs.buffer_arg(),
                treasury: held.buffer.buffer_arg(),
                flags: launch.output.flags().buffer_arg(),
                grants: launch.output.records().buffer_arg(),
                faults: FaultsLaunch::bound(
                    launch.world.faults.buffer_arg(),
                    launch.world.fault_kinds.clone(),
                ),
                count_word,
                capacity: capacity as u32,
                balance: held.base as u32,
            },
        );
        Ok(())
    }
}

#[system(over = Stream<SupportGrant>)]
#[access(writes(Actor::cash, Claimant::granted), faults(ArithmeticOverflow))]
pub fn pay_support(grant: SupportGrant, actors: Actors, claimants: Claimants) {
    let mut household = actors.claim(grant.household);
    household.add_cash(grant.amount);
    let mut claimant = claimants.claim(grant.claimant);
    claimant.set_granted(grant.amount);
}

pub fn support_households() -> Pipeline<SupportGrant> {
    Pipeline::<SupportRequest>::from(request_support)
        .apply(ProRata)
        .fill(pay_support)
        .scatter::<support_grant::treasury, support_grant::amount, treasury::balance>(
            Posting::Debit,
        )
}
