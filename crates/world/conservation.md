# Compile-time checks for cash and goods

The `#[balanced]` attribute checks the entries in a settlement before CubeCL builds GPU code. Use it on one function when the kernel holds both rows. For a transfer split across kernels, put the roles in one annotated implementation and refer to immutable fields of the transaction. A separate implementation can construct the transaction. Put conditions and rounding outside the checked entries.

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

Conditional entries could apply just one side of a transfer.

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

## What still depends on execution

The proof covers the declared entries of one complete settlement. When a settlement spans GPU kernels, the identity assumes each role runs once for the same transaction or matching aggregate. The compiler cannot establish this from a live trade list. The simulation still checks actual totals, row and good assignments, shipment state and arithmetic faults. An out-of-range amount, a missing role or a bad checkpoint can still fail at runtime. The daily audit and rollback remain enabled.

Run `cargo test --release --locked -p bad_econ_world --doc` to compile these examples.
