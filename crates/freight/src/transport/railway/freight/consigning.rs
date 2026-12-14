use super::booking::booking_word;
use super::*;
use crate::transport::{Consignment, TradeBooking};
use bad_econ_compute::{
    gpu::random::mix,
    parallel::group::{Grouped, KeyGroups, store_key},
    system::Tiling,
};
use bad_econ_core::stream::{RecordLoad, StreamStore};
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control, EconomyHost};
use std::ops::Range;

const PRIORITY_BITS: u32 = 31;
const STIR: u32 = 0x9E37_79B1;

pub(super) fn lots(
    world: &World,
    consignments: &StreamStore,
) -> impl Iterator<Item = Range<usize>> + use<> {
    let actors = world.metadata.actors.len();
    let orders = consignments.capacity;
    (0..orders)
        .step_by(actors)
        .map(move |first| first..(first + actors).min(orders))
}

pub(super) fn list(
    host: &EconomyHost<'_>,
    trade: &TradeBooking<'_>,
    consignments: &StreamStore,
    lot: Range<usize>,
) {
    let device = host.device();
    let orders = lot.len();
    let lottery = KeyGroups::new(device, orders);
    let each_order = || Tiling::whole(ITEMS, orders, device.workgroup());
    host.dispatch::<_, ConsigningInput>(list_consignments, each_order(), |_| {
        ConsigningInputLaunch {
            consignments: consignments.records().buffer_arg(),
            consigned: consignments.capacity as u32,
            first: lot.start as u32,
            orders: orders as u32,
            seller_bits: u32::BITS - host.config().actors.leading_zeros(),
            proposals: trade.proposals.buffer_arg(),
            bookings: host.config().transport.rail.freight.bookings.buffer_arg(),
            keys: lottery.keys.buffer_arg(),
            parameters: trade.parameters.launch(),
        }
    });
    let drawn = lottery.sort(device, PRIORITY_BITS);
    host.dispatch::<_, QueueInput>(queue_consignments, each_order(), |_| QueueInputLaunch {
        order: lottery.buffer.buffer_arg(),
        items: drawn.items,
        region: drawn.region,
        orders: orders as u32,
        proposals: trade.proposals.buffer_arg(),
        scratch: trade.scratch.buffer_arg(),
        parameters: trade.parameters.launch(),
    });
}

#[derive(CubeType, CubeLaunch)]
struct ConsigningInput {
    consignments: Words,
    consigned: u32,
    first: u32,
    orders: u32,
    seller_bits: u32,
    proposals: Words,
    bookings: Words,
    keys: Words,
    parameters: EconomyParameters,
}

#[cube]
impl ConsigningInput {
    fn place_in_line(&self, seller: u32, order: u32) -> u32 {
        let bits = self.seller_bits;
        let mask = (1u32 << bits) - 1;
        let seed = mix(self.parameters.settlement_rotation ^ mix(self.parameters.day));
        let stirred = (((seller ^ seed) & mask) * comptime!(STIR)) & mask;
        let shuffled = ((stirred ^ (stirred >> (bits / 2 + 1))) * comptime!(STIR)) & mask;
        let spare = comptime!(PRIORITY_BITS) - bits;
        shuffled << spare | mix(seed ^ mix(order)) >> (32 - spare)
    }
}

#[system(threads)]
fn list_consignments(mut books: Books, mut input: Config<ConsigningInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let order = members.item;
    if order < input.value.orders {
        let consignment = Consignment::load(
            &input.value.consignments,
            input.value.consigned,
            input.value.first + order,
        );
        let seller = consignment.seller;
        input
            .value
            .proposals
            .set(proposal_word(order, ProposalLayout::ACTOR), seller);
        set_proposal_quantity(&mut input.value.proposals, order, consignment.amount);
        input
            .value
            .bookings
            .set(booking_word(order, BookingWords::BUYER), consignment.buyer);
        input
            .value
            .bookings
            .set(booking_word(order, BookingWords::GOOD), consignment.good);
        input.value.bookings.set(
            booking_word(order, BookingWords::BOUGHT),
            consignment.bought,
        );
        let place = input.value.place_in_line(seller, order);
        store_key(&mut input.value.keys, order, place);
    }
}

#[derive(CubeType, CubeLaunch)]
struct QueueInput {
    order: Words,
    items: u32,
    region: u32,
    orders: u32,
    proposals: Words,
    scratch: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
fn queue_consignments(mut control: Control, mut input: Config<QueueInput>, members: Members) {
    let position = members.item;
    if position == 0 {
        control.words[CONSTRUCTED_EVENTS_WORD] = input.value.orders;
    }
    if position < input.value.orders {
        let order =
            Grouped::new(input.value.items, input.value.region).item(&input.value.order, position);
        let seller = input
            .value
            .proposals
            .get(proposal_word(order, ProposalLayout::ACTOR));
        let line = SortedOrders::of(&input.value.parameters);
        input.value.scratch.set(line.peer(position), seller);
        input.value.scratch.set(line.buyer(position), order);
    }
}
