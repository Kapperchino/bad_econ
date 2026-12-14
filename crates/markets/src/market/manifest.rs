use crate::*;
use bad_econ_compute::system::Tiling;
use bad_econ_core::{
    operator::{TradeBook, TradeRows, sort_whole},
    stream::{FieldSpan, RecordLoad, StreamStore},
    system,
    system::Config,
};
use bad_econ_world::{
    host::EconomyHost,
    transport::{Consignment, consignment},
};
use burn_wgpu::CubeTensor;

pub struct Carried<'a> {
    pub good: u32,
    pub buyers: &'a CubeTensor,
    pub first_seller: usize,
    pub book: &'a TradeBook,
    pub carried: &'a TradeBook,
}

impl Carried<'_> {
    pub fn manifest(host: &EconomyHost<'_>, parts: &[Self]) -> Option<StreamStore> {
        let device = host.device();
        let orders = parts
            .iter()
            .map(|part| part.carried.trades.capacity)
            .sum::<usize>();
        (orders > 0).then(|| {
            let gathered = StreamStore::new::<Consignment>(device, "gathered", orders, 0);
            parts
                .iter()
                .fold(0, |first, part| part.gather(host, &gathered, first));
            sort_whole::<Consignment>(
                device,
                &gathered,
                FieldSpan::of::<consignment::buyer>(),
                u32::BITS - host.config().actors.leading_zeros(),
            )
        })
    }

    fn gather(&self, host: &EconomyHost<'_>, gathered: &StreamStore, first: usize) -> usize {
        let orders = self.carried.trades.capacity;
        host.dispatch::<_, ManifestInput>(
            gather_consignments,
            Tiling::whole(ITEMS, orders, host.device().workgroup()),
            |_| ManifestInputLaunch {
                good: self.good,
                buyers: self.buyers.buffer_arg(),
                first_seller: self.first_seller as u32,
                trades: self.book.trades.records().buffer_arg(),
                trade_count: self.book.trades.capacity as u32,
                carried: self.carried.trades.records().buffer_arg(),
                carried_count: orders as u32,
                manifest: gathered.records().buffer_arg(),
                first: first as u32,
                all: gathered.capacity as u32,
            },
        );
        first + orders
    }
}

#[derive(CubeType, CubeLaunch)]
struct ManifestInput {
    good: u32,
    buyers: Words,
    first_seller: u32,
    trades: Words,
    trade_count: u32,
    carried: Words,
    carried_count: u32,
    manifest: Words,
    first: u32,
    all: u32,
}

#[cube]
impl ManifestInput {
    fn bought(&self, claim: u32) -> u32 {
        let trades = TradeRows::new(&self.trades, self.trade_count);
        let mut row = trades.first(claim);
        let mut bought = 0u32;
        while trades.holds(row, claim) {
            bought += trades.trade(row).amount.extract(LOW_WORD);
            row += 1;
        }
        bought
    }
}

#[system(threads)]
fn gather_consignments(mut input: Config<ManifestInput>, members: Members) {
    let row = members.item;
    if row < input.value.carried_count {
        let trade = TradeRows::new(&input.value.carried, input.value.carried_count).trade(row);
        let bought = input.value.bought(trade.claim);
        Consignment::store(
            &mut input.value.manifest,
            input.value.all,
            input.value.first + row,
            Consignment {
                buyer: input.value.buyers.get(trade.claim),
                seller: input.value.first_seller + trade.offer,
                good: input.value.good,
                bought,
                amount: trade.amount,
            },
        );
    }
}
