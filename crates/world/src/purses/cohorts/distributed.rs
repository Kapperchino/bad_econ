use super::super::{HOUSEHOLD_CASH, SavingsPlan, mix};
use super::{BANDS, Cohort, Delivery, Holding};
use crate::tables::{Band, PurseRow, Rank};
use bad_econ_core::{
    groups::{Layer, Parted, Portions, RankedItem, RankedRecord, Ranks},
    model::prelude::*,
    storage::words::{narrowed, native, quotient_up},
    table::At,
};

#[value]
pub struct SavingsPurchase {
    pub plan: SavingsPlan,
    pub good: u32,
    pub units: u32,
    pub price: u64,
    pub draw: u32,
}

#[value]
struct Purchases {
    waiting: Holding,
    delivery: Delivery,
}

#[calculation]
impl Purchases {
    fn new(
        money: Layer,
        band: Cohort,
        split: &Parted,
        order: &SavingsPurchase,
        bought: u32,
    ) -> Purchases {
        let mut waiting = Holding { money, band };
        let mut delivery = Delivery {
            ordinary: Holding::empty(),
            extra: Holding::empty(),
        };
        if bought > 0 {
            waiting = Holding {
                money: split.poorer,
                band: band.part(split.poorer.members),
            };
            delivery = Delivery::new(
                &split.richer,
                &band.without(&waiting.band),
                order.good,
                bought,
                order.price,
            );
        }
        Purchases { waiting, delivery }
    }
}

#[calculation]
impl Portions for Purchases {
    type Item = Holding;

    fn count() -> u32 {
        3u32
    }

    fn part(&self, index: u32) -> Holding {
        match index {
            0 => self.waiting,
            1 => self.delivery.ordinary,
            _ => self.delivery.extra,
        }
    }
}

#[calculation]
fn store(purse: &mut PurseRow, settled: &RankedRecord<Holding>, before: u32) {
    let rank = settled.position;
    let held = &settled.value;
    if rank == 0 {
        purse.broke = held.money.members;
    } else if rank < const { BANDS } {
        let at = At::<Rank>::new(rank - 1);
        purse.members[at] = held.money.members;
        purse.amount[at] = narrowed(held.money.amount);
        purse.height[at] = held.money.height;
    }
    if rank <= max(before, settled.count) {
        held.band.store_holdings(purse, rank);
    }
}

#[calculation]
fn stocked(bands: &Ranks<Band>, plan: &SavingsPlan, band: &Cohort, people: u32) -> bool {
    let bread = band.bread as u32;
    let held = bands.sum(bread);
    let target = native(plan.stock) as u32;
    let delta = max(held, target) - min(held, target);
    let weight = select(target >= held, band.people, bread);
    let total = select(target >= held, people, held);
    let change = bands.allocate(delta, weight, total);
    let stock = select(target >= held, bread + change, bread - change);
    stock >= bands.allocate(native(plan.target) as u32, band.people, people)
}

#[calculation]
pub(crate) fn distribute(
    purse: &mut PurseRow,
    purchase: &SavingsPurchase,
    bands: &Ranks<Band>,
) -> bool {
    let units = purchase.units;
    let plan = &purchase.plan;
    let price = purchase.price;
    let lot = purchase.draw ^ mix(purse.id().row());
    let rank = bands.position();
    let at = At::<Rank>::new(max(rank, 1u32) - 1u32);
    let mut money = Layer {
        members: purse.members[at],
        amount: native(purse.amount[at]),
        height: purse.height[at],
    };
    if rank == 0 {
        money = Layer {
            members: purse.broke,
            amount: 0u64,
            height: 0u32,
        };
    }
    let count = bands.sum((rank > 0u32 && money.members > 0u32) as u32);
    let band = Cohort::at(&purse.view(), rank);
    let wealth = money.amount | band.bread | band.coal | band.wood | band.income | band.arrears;
    let distress = band.hunger.days | band.hunger.squares | band.cold.days | band.cold.squares;
    let limit = (const { u32::MAX } - units) / const { BANDS };
    let unaligned = money.members != band.people || (rank > count && money.members > 0u32);
    let stale = rank > 0u32 && money.members == 0u32 && money.amount != 0u64;
    let hardship = distress != 0u64 || band.hunger.people != 0u32 || band.cold.people != 0u32;
    let rejected = bands.sum((wealth > limit as u64 || hardship || unaligned || stale) as u32);
    let population = bands.total(money.members as u64);
    let plans = native(plan.stock) | native(plan.target) | native(plan.goal) | price | population;
    let eligible_wallet = rejected == 0u32 && plans <= (const { u32::MAX } as u64);
    if eligible_wallet {
        let people = population as u32;
        let ready = stocked(bands, plan, &band, people);
        let goal = quotient_up(native(plan.goal), max(people, 1u32) as u64);
        let unit = max(price, 1u64);
        let threshold = goal + unit;
        let mut split = Parted {
            poorer: money,
            richer: Layer::empty(),
        };
        let mut amount = 0u32;
        if money.members > 0u32 && ready && money.amount >= threshold {
            split = money.part(threshold, mix(lot + rank), const { HOUSEHOLD_CASH.shape });
            let available = split.richer.amount - goal * (split.richer.members as u64);
            let buyers = max(split.richer.members, 1u32);
            amount = (available as u32) / buyers / (unit as u32) * buyers;
        }
        let eligible = min(amount, split.richer.members);
        let all = bands.sum(amount);
        let members = bands.sum(split.richer.members);
        let supplied = min(units, all);
        let first = min(supplied, members);
        let ordinary = bands.allocate(first, eligible, members);
        let extra = bands.allocate(supplied - first, amount - eligible, all - members);
        let bought = ordinary + extra;
        let purchases = Purchases::new(money, band, &split, purchase, bought);
        let settled = bands.compact::<Purchases>(&purchases);
        store(purse, &settled, count);
    }
    eligible_wallet
}
