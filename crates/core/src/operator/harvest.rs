use super::rows::{Records, RecordsLaunch};
use crate::{
    stream::{FieldSpan, Placed, Record, StreamStore},
    system,
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    capabilities::Backend,
    parallel::{ScanHierarchy, scan},
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::sync::Arc;

const EXPECTED_MIN_ROWS: usize = 4096;
const ROWS_PER_EXPECTED: usize = 64;
const EXPECTED_MAX_RECORDS: usize = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum HarvestPass {
    Mark,
    Pack,
}

#[derive(CubeType, CubeLaunch)]
struct HarvestInput {
    flags: Words,
    records: Records,
    places: Words,
    packed: Words,
    rows: u32,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
    #[cube(comptime)]
    width: u32,
    #[cube(comptime)]
    pass: HarvestPass,
}

#[cube]
impl HarvestInput {
    fn pack(&mut self, row: u32) {
        let place = self.places.get(row) - 1;
        let first = 1 + place * comptime!(self.width);
        self.packed.set(first, row);
        #[unroll]
        for at in 0..comptime!(self.fields.len()) {
            let field = comptime!(self.fields[at]);
            #[unroll]
            for word in 0..comptime!(field.words) {
                let value = self.records.word_at(row, field, word);
                self.packed
                    .set(first + 1 + comptime!(field.start) + word, value);
            }
        }
    }
}

#[system(threads)]
fn pack_listed(input: Config<HarvestInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let listed = input.flags.get(row) != 0;
        match comptime!(input.pass) {
            HarvestPass::Mark => input.places.set(row, u32::cast_from(listed)),
            HarvestPass::Pack => {
                if row == 0 {
                    input.packed.set(0u32, input.places.get(input.rows - 1));
                }
                if listed {
                    input.pack(row);
                }
            }
        }
    }
}

fn expected(device: &Device, rows: usize) -> usize {
    match (device.capabilities.backend, rows) {
        (Backend::Metal, EXPECTED_MIN_ROWS..) => {
            (rows / ROWS_PER_EXPECTED).min(EXPECTED_MAX_RECORDS)
        }
        _ => 0,
    }
}

pub fn harvest<R: Record>(device: &Device, list: &StreamStore) -> Result<Vec<Placed<R::Host>>> {
    let rows = list.capacity;
    let width = 1 + R::WORDS;
    let places = device.empty(
        ScanHierarchy::new(0, rows, device.workgroup(), 1)
            .end
            .max(1),
    );
    let packed = device.empty(1 + rows * width);
    let launch = |pass| {
        dispatch(
            device,
            pack_listed,
            Tiling::items(rows),
            HarvestInputLaunch {
                flags: list.flags().buffer_arg(),
                records: RecordsLaunch::of(list),
                places: places.buffer_arg(),
                packed: packed.buffer_arg(),
                rows: rows as u32,
                fields: R::fields().into(),
                width: width as u32,
                pass,
            },
        );
    };
    match rows {
        0 => Ok(Vec::new()),
        _ => {
            launch(HarvestPass::Mark);
            scan(device, &places, 0, rows);
            launch(HarvestPass::Pack);
            Ok(device
                .read_counted(&packed, width, expected(device, rows))?
                .chunks_exact(width)
                .map(|words| Placed {
                    row: words[0],
                    record: R::decode(&words[1..], 1, 0),
                })
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ticks, record};
    use bad_econ_compute::testing::device;

    #[record]
    pub struct Wish {
        good: u32,
        price: Ticks,
        turn: u32,
    }

    #[test]
    fn listed_records_come_back_in_row_order_on_gpu() -> Result<()> {
        let device = device(64)?.metered();
        for [rows, spacing] in [[1usize, 1usize], [33, 7], [257, 3], [4097, 2], [4097, 701]] {
            let records = (0..rows as u32)
                .filter(|row| row.is_multiple_of(spacing as u32))
                .map(|row| Placed {
                    row,
                    record: WishHost {
                        good: row * 3,
                        price: u64::from(row) << 31,
                        turn: rows as u32 - row,
                    },
                })
                .collect::<Vec<_>>();
            let reversed = records.iter().rev().copied().collect::<Vec<_>>();
            let list = StreamStore::placed::<Wish>(&device, rows, &reversed);
            let before = device.readbacks.bytes();
            assert_eq!(
                harvest::<Wish>(&device, &list)?,
                records,
                "{rows} by {spacing}"
            );
            let read = records.len().max(expected(&device, rows));
            let needed = ((1 + read * (1 + Wish::WORDS)) * size_of::<u32>()) as u64;
            assert!((needed..2 * needed).contains(&(device.readbacks.bytes() - before)));
        }
        assert_eq!(
            harvest::<Wish>(&device, &StreamStore::vacant::<Wish>(&device))?,
            []
        );
        Ok(())
    }
}
