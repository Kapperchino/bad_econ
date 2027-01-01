use super::*;
use crate::purses::{PurchaseDraw, SavingsPurchase};
use crate::tables::Band;
use bad_econ_core::groups::Ranks;

const ROWS: usize = 8195;

#[calculation]
fn order(row: u32) -> SavingsPurchase {
    let seed = mix(row);
    let case = row % 17u32;
    let kind = row % 4u32;
    let good = match kind {
        0 => good_word(Good::Clothes),
        1 => good_word(Good::Bread),
        2 => good_word(Good::Coal),
        _ => good_word(Good::Wood),
    };
    SavingsPurchase {
        plan: SavingsPlan {
            stock: ticks(
                select(case == 16, const { u32::MAX }, seed % 2000u32),
                (case == 13) as u32,
            ),
            target: ticks(row % 301u32, 0),
            goal: ticks(row % 97u32, 0),
        },
        units: select(row & 15u32 == 0u32 || case == 10, 0u32, seed % 779u32),
        price: native(ticks(1u32 + mix(seed) % 165u32, (case == 12) as u32)),
        draw: mix(row + 42u32),
        good,
    }
}

#[model]
fn scalar_order(actor: &Actor, wallets: Wallets) {
    let row = actor.id().row();
    if row < const { ROWS as u32 } && native(actor.shortage) == 0 {
        let buy = order(row);
        let draw = PurchaseDraw {
            savings: buy.draw,
            spending: 0u32,
        };
        wallets.spend_drawn(row, &buy.plan, buy.good, buy.units, buy.price, draw);
    }
}

#[model]
fn shared_order(actor: &mut Actor, wallets: Wallets, bands: Ranks<Band>) {
    let row = actor.id().row();
    if row < const { ROWS as u32 } {
        let done = wallets.try_spend_together(row, &order(row), &bands);
        query(|| {
            once(|| {
                actor.shortage = ticks(done as u32, 0);
            });
        });
    }
}

fn savings_accounts() -> Result<World> {
    let mut world = households(ROWS)?;
    world.fill::<Purse>(|purse, row| {
        let kind = row % 17;
        let used = match kind {
            0 => 0,
            1 | 2 => row % HOUSEHOLD_BANDS,
            _ => HOUSEHOLD_BANDS - 1,
        };
        let broke = (row % 11) as u32;
        purse.set_broke(row, broke);
        purse.set_people(row, 0, broke);
        purse.set_bread(row, 0, u64::from(broke));
        for slot in (0..used).filter(|&slot| (kind, slot) != (9, 2)) {
            let rank = slot + 1;
            let members = match (kind, slot) {
                (15, 6) => 0,
                _ => 2 + ((row * 31 + slot * 43) % 257) as u32,
            };
            let weight = u64::from(members);
            let cash = match kind {
                3 => (1u64 << 36) + weight * 160,
                4 => weight * 100,
                15 => weight * 100 + 1,
                _ => weight * 48 * rank as u64,
            };
            let height = match kind {
                4 => 655360,
                _ => 262144 + slot as u32 * 131072,
            };
            purse.set_members(row, slot, members);
            purse.set_amount(row, slot, cash);
            purse.set_height(row, slot, height);
            let people = match (kind, slot) {
                (5, 1) => members + 1,
                (5, 2) => members - 1,
                _ => members,
            };
            purse.set_people(row, rank, people);
            purse.set_working(row, rank, people / 2);
            purse.set_eaten(row, rank, people / 3);
            purse.set_warmed(row, rank, people / 4);
            purse.set_bread(row, rank, weight * 3);
            purse.set_coal(row, rank, weight + 5);
            purse.set_wood(row, rank, weight + 1);
            purse.set_arrears(row, rank, weight * 139);
            let income = match kind {
                6 => weight << 35,
                10 => u64::from(u32::MAX / BANDS),
                11 => u64::from(u32::MAX / BANDS) + 1,
                _ => weight * 1_000_000,
            };
            purse.set_income(row, rank, income);
            if matches!(kind, 7 | 8) {
                let trial = rank * TRIALS + kind - 7;
                purse.set_sufferers(row, trial, members);
                purse.set_suffered(row, trial, weight * 31);
                purse.set_squared(row, trial, weight << 34);
            }
        }
    });
    Ok(world)
}

#[test]
fn distributed_savings_match_serial_settlement_for_mixed_wallets_on_gpu() -> Result<()> {
    let scalar = savings_accounts()?;
    let shared = savings_accounts()?;
    for pass in 0..3 {
        scalar.play().run(scalar_order);
        scalar.check()?;
        shared.play().run(shared_order).run(scalar_order);
        shared.check()?;
        if pass == 0 {
            let actors = shared.read::<Actor>()?;
            for row in 0..ROWS {
                let narrow = !matches!(row % 17, 3 | 5..=9 | 11..=13 | 15);
                assert_eq!(
                    actors.shortage(row),
                    u64::from(narrow),
                    "eligibility at row {row}"
                );
            }
        }
        let expected = history(&scalar, Version::Live)?;
        let actual = history(&shared, Version::Live)?;
        assert_eq!(actual.len(), expected.len());
        for (row, (got, want)) in actual
            .chunks_exact(PURSE_WORDS)
            .zip(expected.chunks_exact(PURSE_WORDS))
            .enumerate()
        {
            assert_eq!(got, want, "pass {pass}, row {row}");
        }
    }
    Ok(())
}
