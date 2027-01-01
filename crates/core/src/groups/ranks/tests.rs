use super::*;
use crate::{
    model, table,
    table::At,
    testing::{device, run_cases},
};
use anyhow::Result;

struct LotSlots<const N: u32>;

impl<const N: u32> Key for LotSlots<N> {
    const COUNT: KeyCount = KeyCount::Fixed(N);
}

#[table]
pub struct Batch {
    seed: u32,
    order: Indexed<LotSlots<16>, u32>,
    pieces: Indexed<LotSlots<16>, u64>,
    length: Indexed<LotSlots<16>, u32>,
    share: Indexed<LotSlots<16>, u32>,
}

#[value(mutable, exchange)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Lot {
    key: u32,
    pieces: u64,
}

#[calculation]
impl RankedItem for Lot {
    type Measure = Lot;

    fn empty() -> Lot {
        Lot {
            key: 0,
            pieces: 0u64,
        }
    }

    fn present(&self) -> bool {
        self.pieces != 0u64
    }

    fn unranked(&self) -> bool {
        self.key == 0
    }

    fn order(&self) -> u32 {
        self.key
    }

    fn measure(value: &Lot) -> Lot {
        *value
    }

    fn loss(value: &Lot, other: &Lot) -> f32 {
        (other.key - value.key) as f32
    }

    fn combine(value: &Lot, other: &Lot) -> Lot {
        Lot {
            key: value.key,
            pieces: value.pieces | other.pieces,
        }
    }
}

#[value]
struct Input {
    seed: u32,
    rank: u32,
}

#[calculation]
impl Portions for Input {
    type Item = Lot;

    fn count() -> u32 {
        3u32
    }

    fn part(&self, index: u32) -> Lot {
        let id = self.rank * 3 + index;
        let key = (id * 17 + self.seed) % 13;
        let present = (id + 1) * self.seed % 23 > self.seed % 11;
        Lot {
            key,
            pieces: select(present, 1u64 << (id as u64 + 16u64), 0u64),
        }
    }
}

#[model]
fn compact<K: Key>(row: &mut Batch, ranks: Ranks<K>) {
    let rank = ranks.position();
    let input = Input {
        seed: row.seed,
        rank,
    };
    let record = ranks.compact::<Input>(&input);
    let weight = select(row.seed % 2 == 0, rank + 1, const { u32::MAX } - rank);
    let amount = const { u32::MAX } - rank * 17;
    let total = select(row.seed == 0, 0u32, const { u32::MAX } - row.seed);
    let share = ranks.allocate(amount, weight, total);
    if record.position < const { Ranks::<K>::COUNT } {
        let at = At::<LotSlots<16>>::new(record.position);
        row.order[at] = record.value.key;
        row.pieces[at] = record.value.pieces;
        row.length[at] = record.count;
        row.share[at] = share;
    }
}

fn expected(seed: u32, capacity: usize) -> Vec<Lot> {
    let mut result = vec![Lot::default()];
    for id in (0..capacity as u32 * 3).filter(|id| (id + 1) * seed % 23 > seed % 11) {
        let key = (id * 17 + seed) % 13;
        let pieces = 1u64 << (id + 16);
        match key {
            0 => result[0].pieces |= pieces,
            _ => {
                let place = result.partition_point(|lot| lot.key <= key);
                result.insert(place, Lot { key, pieces });
            }
        }
        if result.len() > capacity {
            let at = (1..capacity)
                .min_by_key(|&i| result[i + 1].key - result[i].key)
                .unwrap();
            let next = result.remove(at + 1);
            result[at].pieces |= next.pieces;
        }
    }
    result
}

fn check<const N: u32>() -> Result<()> {
    let rows = run_cases::<Batch, _>(
        &device(64)?,
        0u32..73,
        |rows, row, seed| rows.set_seed(row, seed),
        compact::<LotSlots<N>>::default(),
    )?;
    for row in 0..73 {
        let seed = row as u32;
        let lots = expected(seed, N as usize);
        let mut prefix = 0u64;
        for i in 0..N as usize {
            let actual = Lot {
                key: rows.order(row, i),
                pieces: rows.pieces(row, i),
            };
            assert_eq!(
                actual,
                lots.get(i).copied().unwrap_or_default(),
                "size {N}, row {row}, rank {i}"
            );
            assert_eq!(rows.length(row, i) as usize, lots.len() - 1);
            let weight = if seed.is_multiple_of(2) {
                i as u64 + 1
            } else {
                u64::from(u32::MAX) - i as u64
            };
            let amount = u64::from(u32::MAX) - i as u64 * 17;
            let total = if seed == 0 {
                1
            } else {
                u64::from(u32::MAX - seed)
            };
            let through = (prefix + weight).min(total);
            let share = amount * through / total - amount * prefix / total;
            assert_eq!(
                u64::from(rows.share(row, i)),
                share,
                "size {N}, row {row}, rank {i}"
            );
            prefix = through;
        }
    }
    Ok(())
}

#[test]
fn ranked_compaction_preserves_order_ties_and_full_width_payloads_on_gpu() -> Result<()> {
    check::<2>()?;
    check::<7>()?;
    check::<8>()?;
    check::<10>()?;
    check::<11>()?;
    check::<16>()
}
