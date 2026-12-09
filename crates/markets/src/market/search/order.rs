use super::*;
use bad_econ_compute::parallel::bits::{next_power_of_two, pack_pair};
use bad_econ_compute::parallel::sort::sort_pairs;

pub const ORDER_LIMIT: u32 = 2048;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MemberOrder {
    Price,
    Location,
}

#[cube]
fn member_key(scratch: &Words, actors: u32, member: u32, #[comptime] order: MemberOrder) -> u32 {
    match comptime!(order) {
        MemberOrder::Price => index::Supply::load(scratch, member).quote,
        MemberOrder::Location => {
            Columns::<ScratchRegion>::new(scratch, actors).get(ScratchRegion::EMPTY_KEYS, member)
        }
    }
}

#[cube]
pub(super) fn order_members(
    scratch: &Words,
    actors: u32,
    keys: &mut Shared<[u64]>,
    count: u32,
    #[comptime] order: MemberOrder,
    members: &Members,
) {
    let length = next_power_of_two(count);
    let mut member = members.unit;
    while member < length {
        let slot = min(member, max(count, 1) - 1);
        keys[member as usize] = select(
            member < count,
            pack_pair(member_key(scratch, actors, slot, order), member),
            u64::cast_from(-1i64),
        );
        member += members.width;
    }
    sync_cube();
    sort_pairs(keys, length, members);
}
