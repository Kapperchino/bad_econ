# Compile-time checks for cash and goods

The `#[balanced]` attribute checks the entries in a settlement before CubeCL builds GPU code. Use it on one function when the kernel holds both rows. For a transfer split across kernels, put the roles in one annotated implementation and refer to immutable fields of the transaction. A separate implementation can construct the transaction. Compute rounded quantities before entering the checked settlement.

## What the compiler proves

Write each change as a sum of signed quantities. Each amount parameter or transaction field is an independent variable. For each variable the checker requires a zero coefficient in each of these equations.

- Cash includes cash on hand, escrow, reserves, pending rent, taxes, charges, public and strike funds, foreign credit and bank and treasury balances.
- Public funds plus relief and public wages minus revenue must balance independently.
- Each good has its own equation. Inventory, goods in transit, inputs used and final consumption count positively. Production and household output count negatively. Lab and machine use count as consumption.

The checker expands subtraction into signed terms. If every coefficient is zero, substituting any representable amounts leaves zero. Summing complete settlements preserves the same identity by linearity. An implicit good such as a machine's maintenance material is named on the attribute and must match the inventory key in the equation.

For example, an escrow deposit preserves cash for every value of `amount`.

```no_run
# fn main() {}
use bad_econ_core::{Ticks, balanced, table};
use cubecl::prelude::*;

#[table]
pub struct Wallet {
    #[ledger]
    cash: Ticks,
    #[ledger]
    escrow: Ticks,
}

#[balanced]
fn reserve(row: &mut WalletRow, amount: Ticks) {
    row.sub_cash(amount);
    row.add_escrow(amount);
}
```

## Rejected settlements

A credit without a debit creates cash.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table};
# use cubecl::prelude::*;
# #[table]
# pub struct Wallet { #[ledger] cash: Ticks }
#[balanced]
fn mint(row: &mut WalletRow, amount: Ticks) {
    row.add_cash(amount);
}
```

The compiler treats two independently computed amounts as different even if a particular simulation happens to give them the same value.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table};
# use cubecl::prelude::*;
# #[table]
# pub struct Wallet { #[ledger] cash: Ticks }
#[derive(CubeType)]
pub struct Order {
    price: Ticks,
    cost: Ticks,
}

#[balanced]
impl Order {
    fn pay(&self, buyer: &mut WalletRow) {
        buyer.sub_cash(self.price);
    }

    fn receive(&self, seller: &mut WalletRow) {
        seller.add_cash(self.cost);
    }
}
```

Moving units between different goods leaves two nonzero balances.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table, table::At};
# use bad_econ_world::tables::EachGood;
# use cubecl::prelude::*;
# #[table]
# pub struct Warehouse { #[ledger] inventory: Indexed<EachGood, Ticks> }
#[balanced]
fn swap(row: &mut WarehouseRow, wheat: At<EachGood>, flour: At<EachGood>, units: Ticks) {
    row.sub_inventory(wheat, units);
    row.add_inventory(flour, units);
}
```

A one-sided condition could apply only half of a transfer.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table};
# use cubecl::prelude::*;
# #[table]
# pub struct Wallet { #[ledger] cash: Ticks }
#[balanced]
fn conditional(a: &mut WalletRow, b: &mut WalletRow, amount: Ticks, count: u32) {
    a.sub_cash(amount);
    if count > 0 {
        b.add_cash(amount);
    }
}
```

Protected columns omit general setters and takers. The generated posting methods and raw storage access stay inside the table's crate.

```compile_fail,E0599
use bad_econ_world::tables::ActorRow;
fn overwrite(row: &mut ActorRow) {
    row.set_cash(row.cash());
}
```

## Goods in transit

For each row in each role the compiler checks three more identities.

- Total transit equals the sum of transit across goods.
- Transit for each good equals its arriving slots plus its slots waiting for cartage.
- Road freight equals the sum of all slots waiting for cartage.

These equations describe changes to the row. They preserve a valid initial state. Booking, dispatch by road or rail, and delivery each preserve all three. An exhaustive `if` comparing a name to a literal is accepted only when both arms have the same net effect in every equation.

For example, removing a scheduled delivery from transit without clearing the slot would allow the same goods to arrive again.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table, table::At};
# use bad_econ_world::tables::{EachGood, RingSlot};
# use cubecl::prelude::*;
# #[table]
# pub struct Warehouse {
#     #[ledger] inventory: Indexed<EachGood, Ticks>,
#     #[ledger] transit: Ticks,
#     #[ledger] goods_transit: Indexed<EachGood, Ticks>,
#     #[ledger] shipments: Indexed<(EachGood, RingSlot), Ticks>,
# }
#[balanced]
fn deliver(row: &mut WarehouseRow, good: At<EachGood>, slot: At<RingSlot>, amount: Ticks) {
    row.sub_transit(amount);
    row.sub_goods_transit(good, amount);
    row.add_inventory(good, amount);
}
```

Both branches must account for the goods they remove from the waiting list.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table, table::At};
# use bad_econ_world::tables::{EachGood, RingSlot};
# use cubecl::prelude::*;
# #[table]
# pub struct Warehouse {
#     #[ledger] road_freight: Ticks,
#     #[ledger] awaiting_cartage: Indexed<(EachGood, RingSlot), Ticks>,
#     #[ledger] shipments: Indexed<(EachGood, RingSlot), Ticks>,
# }
#[balanced]
fn dispatch(row: &mut WarehouseRow, good: At<EachGood>, slot: At<RingSlot>, units: Ticks, mode: u32) {
    row.sub_awaiting_cartage(good, slot, units);
    row.sub_road_freight(units);
    if mode == 0 {
        row.add_shipments(good, slot, units);
    } else {
    }
}
```

## Payments across kernels

A route specifies its debit rows, credit rows and tally keys. `#[system]` checks the iteration domain of each endpoint. A debit adds the same amount it withdrew to the outgoing tally. A credit binds the incoming tally value once and deposits it. The receiver must call `collect` once in a top-level statement. The engine schedules the two endpoints together in order via `Play::settle` or `Series::settlement`. This applies to migration fares, cartage and rents.

```no_run
# fn main() {}
use bad_econ_core::{play::Play, system};
use bad_econ_world::{
    clearing::{Arrivals, Incoming, Outgoing, pay_move},
    tables::{Actor, ActorRow},
};

#[system(over = Actor)]
fn send(mut row: ActorRow, mut fares: Outgoing<Arrivals<Actor>>) {
    let key = row.id().row();
    let amount = row.cash();
    pay_move(&mut row, &mut fares, key, amount);
}

#[system(over = Actor)]
fn receive(mut row: ActorRow, fares: Incoming<Arrivals<Actor>>) {
    let key = row.id().row();
    fares.collect(&mut row, key);
}

fn settle(day: &Play<'_>) {
    day.settle(send(), receive());
}
```

An endpoint alone cannot be launched.

```compile_fail,E0277
# fn main() {}
# use bad_econ_core::{play::Play, settlement::{Debit, Route}, system::System};
fn incomplete<R: Route>(day: &Play<'_>, pay: Debit<R, impl System>) {
    day.run(pay);
}
```

Two different routes cannot be paired even if they both transfer cash.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::{play::Play, settlement::{Debit, Credit}, system::System};
# use bad_econ_world::{clearing::{Arrivals, Rents}, tables::Actor};
fn mixed(day: &Play<'_>, pay: Debit<Arrivals<Actor>, impl System>, rent: Credit<Rents, impl System>) {
    day.settle(pay, rent);
}
```

A kernel iterating over landlords cannot stand in for one over all actors.

```compile_fail,E0271
# fn main() {}
# use bad_econ_core::system;
# use bad_econ_world::{clearing::{Outgoing, Arrivals}, tables::{Actor, Landlord}};
#[system(over = Landlord)]
fn wrong_rows(fares: Outgoing<Arrivals<Actor>>) {}
```

The receiving kernel cannot collect twice or skip collection on some rows.

```compile_fail
# fn main() {}
# use bad_econ_core::system;
# use bad_econ_world::{clearing::{Incoming, Arrivals}, tables::{Actor, ActorRow}};
#[system(over = Actor)]
fn duplicate(mut row: ActorRow, fares: Incoming<Arrivals<Actor>>) {
    let key = row.id().row();
    fares.collect(&mut row, key);
    fares.collect(&mut row, key);
}
```

```compile_fail
# fn main() {}
# use bad_econ_core::system;
# use bad_econ_world::{clearing::{Incoming, Arrivals}, tables::{Actor, ActorRow}};
#[system(over = Actor)]
fn partial(mut row: ActorRow, fares: Incoming<Arrivals<Actor>>) {
    let key = row.id().row();
    if key == 0 {
        fares.collect(&mut row, key);
    }
}
```

A payer cannot withdraw one amount and post another. The compiler compares each symbolic amount with its own debit.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced};
# use bad_econ_world::{clearing::{Outgoing, Arrivals}, tables::{Actor, ActorRow}};
# use cubecl::prelude::*;
#[balanced]
fn wrong_fare(payer: &mut ActorRow, fares: &mut Outgoing<Arrivals<Actor>>, key: u32,
              charge: Ticks, sent: Ticks) {
    payer.sub_cash(charge);
    fares.add_payment(key, sent);
}
```

Renaming a payment parameter type cannot turn it into an ordinary system parameter.

```compile_fail,E0277
# fn main() {}
# use bad_econ_core::system;
# use bad_econ_world::{clearing::{Outgoing, Arrivals}, tables::Actor};
type Fares = Outgoing<Arrivals<Actor>>;

#[system(over = Actor)]
fn unpaired(fares: Fares) {}
```

## Tally arithmetic

Each payment occupies two 32-bit words. Compile-time assertions pin the size and word order to the tick layout. Let `B = 2^32`. A payment with words `low` and `high` represents `low + B × high`.

An atomic addition to the low word returns its previous value. If the sum crosses `B`, the posting adds one carry to the high word. Each wrap subtracts exactly `B` from the low sum and contributes exactly `B` through the high word. Atomic operations on the low word are ordered, so each wrap is counted once. The high additions commute. After all writers finish, the two words encode the exact total whenever it fits in 64 bits. The receiving kernel must run after the posting kernel finishes.

## What still depends on execution

The proof assumes valid initial balances, representable arithmetic and correct runtime keys. The scheduler checks the types and order of the paired passes. Actual row membership, key coverage, trade quantities across separate kernels, dispatch success and concurrent writes still depend on execution. The simulation checks totals, shipment state and arithmetic faults on the GPU. Daily audit and rollback remain enabled.

Run `cargo test --release --locked -p bad_econ_world --doc` to compile these examples.
