use super::{FieldSpan, Record, RecordLoad, StreamInput, StreamInputExpand, Words};
use crate::{
    Ticks,
    system::{StandIns, SystemParam, Unit},
    table::Column,
};
use bad_econ_compute::kernel::prelude::*;

#[derive(KernelType)]
pub struct Granted<R: Record> {
    pub request: R,
    pub granted: Ticks,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrantedHost<H> {
    pub request: H,
    pub granted: u64,
}

impl<R: Record> Granted<R> {
    pub const GRANT: FieldSpan = FieldSpan {
        start: R::WORDS as u32,
        words: Ticks::WORDS as u32,
    };
}

#[device_fn]
impl<R: Record> RecordLoad for Granted<R> {
    fn load(words: &Words, capacity: u32, row: u32) -> Granted<R> {
        Granted::<R> {
            request: R::load(words, capacity, row),
            granted: words.amount(
                comptime!(R::WORDS as u32) * capacity + row * comptime!(Ticks::WORDS as u32),
            ),
        }
    }

    fn store(words: &mut Words, capacity: u32, row: u32, value: Granted<R>) {
        R::store(words, capacity, row, value.request);
        words.set_amount(
            comptime!(R::WORDS as u32) * capacity + row * comptime!(Ticks::WORDS as u32),
            value.granted,
        );
    }
}

impl<R: Record> Record for Granted<R> {
    const NAME: &'static str = R::NAME;
    const WORDS: usize = R::WORDS + Ticks::WORDS;
    type Host = GrantedHost<R::Host>;

    fn fields() -> Vec<FieldSpan> {
        R::fields().into_iter().chain([Self::GRANT]).collect()
    }

    fn decode(words: &[u32], capacity: usize, row: usize) -> Self::Host {
        GrantedHost {
            request: R::decode(words, capacity, row),
            granted: Ticks::decode(&words[R::WORDS * capacity + row * Ticks::WORDS..]),
        }
    }

    fn encode(hosts: &[Self::Host], capacity: usize) -> Vec<u32> {
        let requests = hosts.iter().map(|host| host.request).collect::<Vec<_>>();
        let mut words = R::encode(&requests, capacity);
        hosts
            .iter()
            .for_each(|host| Ticks::encode(host.granted, &mut words));
        words.resize(Self::WORDS * capacity, 0);
        words
    }
}

impl<R: Record> SystemParam for Granted<R> {
    fn stand_ins() -> StandIns {
        StreamInput::stand_ins(R::NAME)
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        StreamInputExpand::record::<Granted<R>>(unit)
    }
}
