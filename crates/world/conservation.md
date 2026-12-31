# Compile-time checks for settlements

The `#[balanced]` attribute checks the entries in a settlement before the engine builds GPU code. Use it on one function when the rule holds both rows. For a transfer split across rules, put the roles in one annotated implementation and refer to immutable fields of the transaction. A separate implementation can construct the transaction. Compute rounded quantities before entering the checked settlement.

The `world` and `enterprise` crates enable `bad_econ_core`'s `economy-ledger` feature for these settlement rules. Other simulations can define their own [conserved quantities](../core/README.md#model-rules-and-engine-decisions) without this feature.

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
use bad_econ_core::model::prelude::*;

#[table]
pub struct Wallet {
    #[ledger]
    cash: Ticks,
    #[ledger]
    escrow: Ticks,
}

#[balanced]
fn reserve(row: &mut WalletRow, amount: Ticks) {
    row.cash -= amount;
    row.escrow += amount;
}
```

## Rejected settlements

A credit without a debit creates cash.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table};
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Wallet { #[ledger] cash: Ticks }
#[balanced]
fn mint(row: &mut WalletRow, amount: Ticks) {
    row.cash += amount;
}
```

The compiler treats two independently computed amounts as different even if a particular simulation happens to give them the same value.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table};
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Wallet { #[ledger] cash: Ticks }
#[value]
pub struct Order {
    price: Ticks,
    cost: Ticks,
}

#[balanced]
impl Order {
    fn pay(&self, buyer: &mut WalletRow) {
        buyer.cash -= self.price;
    }

    fn receive(&self, seller: &mut WalletRow) {
        seller.cash += self.cost;
    }
}
```

Moving units between different goods leaves two nonzero balances.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table, table::At};
# use bad_econ_world::tables::EachGood;
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Warehouse { #[ledger] inventory: Indexed<EachGood, Ticks> }
#[balanced]
fn swap(row: &mut WarehouseRow, wheat: At<EachGood>, flour: At<EachGood>, units: Ticks) {
    row.inventory[wheat] -= units;
    row.inventory[flour] += units;
}
```

A one-sided condition could apply only half of a transfer.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table};
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Wallet { #[ledger] cash: Ticks }
#[balanced]
fn conditional(a: &mut WalletRow, b: &mut WalletRow, amount: Ticks, count: u32) {
    a.cash -= amount;
    if count > 0 {
        b.cash += amount;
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
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Warehouse {
#     #[ledger] inventory: Indexed<EachGood, Ticks>,
#     #[ledger] transit: Ticks,
#     #[ledger] goods_transit: Indexed<EachGood, Ticks>,
#     #[ledger] shipments: Indexed<(EachGood, RingSlot), Ticks>,
# }
#[balanced]
fn deliver(row: &mut WarehouseRow, good: At<EachGood>, slot: At<RingSlot>, amount: Ticks) {
    row.transit -= amount;
    row.goods_transit[good] -= amount;
    row.inventory[good] += amount;
}
```

Both branches must account for the goods they remove from the waiting list.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table, table::At};
# use bad_econ_world::tables::{EachGood, RingSlot};
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Warehouse {
#     #[ledger] road_freight: Ticks,
#     #[ledger] awaiting_cartage: Indexed<(EachGood, RingSlot), Ticks>,
#     #[ledger] shipments: Indexed<(EachGood, RingSlot), Ticks>,
# }
#[balanced]
fn dispatch(row: &mut WarehouseRow, good: At<EachGood>, slot: At<RingSlot>, units: Ticks, mode: u32) {
    row.awaiting_cartage[good][slot] -= units;
    row.road_freight -= units;
    if mode == 0 {
        row.shipments[good][slot] += units;
    } else {
    }
}
```

## Payments across kernels

A route specifies its debit rows, credit rows and tally keys. `#[model]` checks the iteration domain of each endpoint. A debit adds the same amount it withdrew to the outgoing tally. A credit binds the incoming tally value once and deposits it. The receiver must call `collect` once in a top-level statement. The engine schedules the two endpoints together in order via `Play::settle` or `Series::settlement`. This applies to migration fares, cartage and rents.

```no_run
# fn main() {}
# use bad_econ_core::model::prelude::*;
use bad_econ_core::{play::Play, model};
use bad_econ_world::{
    clearing::{Arrivals, Incoming, Outgoing, pay_move},
    tables::{Actor, ActorRow},
};

#[model(Actor)]
fn send(row: &mut Actor, mut fares: Outgoing<Arrivals<Actor>>) {
    let key = row.id().row();
    let amount = row.cash;
    pay_move(&mut row, &mut fares, key, amount);
}

#[model(Actor)]
fn receive(row: &mut Actor, fares: Incoming<Arrivals<Actor>>) {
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

A rule iterating over landlords cannot stand in for one over all actors.

```compile_fail,E0271
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::model;
# use bad_econ_world::{clearing::{Outgoing, Arrivals}, tables::{Actor, Landlord}};
#[model(Landlord)]
fn wrong_rows(fares: Outgoing<Arrivals<Actor>>) {}
```

The receiving rule cannot collect twice or skip collection on some rows.

```compile_fail
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::model;
# use bad_econ_world::{clearing::{Incoming, Arrivals}, tables::{Actor, ActorRow}};
#[model(Actor)]
fn duplicate(row: &mut Actor, fares: Incoming<Arrivals<Actor>>) {
    let key = row.id().row();
    fares.collect(&mut row, key);
    fares.collect(&mut row, key);
}
```

```compile_fail
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::model;
# use bad_econ_world::{clearing::{Incoming, Arrivals}, tables::{Actor, ActorRow}};
#[model(Actor)]
fn partial(row: &mut Actor, fares: Incoming<Arrivals<Actor>>) {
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
# use bad_econ_core::model::prelude::*;
#[balanced]
fn wrong_fare(payer: &mut ActorRow, fares: &mut Outgoing<Arrivals<Actor>>, key: u32,
              charge: Ticks, sent: Ticks) {
    payer.cash -= charge;
    fares.add_payment(key, sent);
}
```

Renaming a payment parameter type cannot turn it into an ordinary system parameter.

```compile_fail,E0277
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::model;
# use bad_econ_world::{clearing::{Outgoing, Arrivals}, tables::Actor};
type Fares = Outgoing<Arrivals<Actor>>;

#[model(Actor)]
fn unpaired(fares: Fares) {}
```

## Tally arithmetic

Each payment occupies two 32-bit words. Compile-time assertions pin the size and word order to the tick layout. Let `B = 2^32`. A payment with words `low` and `high` represents `low + B × high`.

An atomic addition to the low word returns its previous value. If the sum crosses `B`, the posting adds one carry to the high word. Each wrap subtracts exactly `B` from the low sum and contributes exactly `B` through the high word. Atomic operations on the low word are ordered, so each wrap is counted once. The high additions commute. After all writers finish, the two words encode the exact total whenever it fits in 64 bits. The receiving rule must run after the posting kernel finishes.

## Amounts and rounding

`#[proven]` normalizes sums of immutable tick amounts and matches the result fields actually returned. It accepts equalities and upper or lower bounds. Each input is nonnegative. A minimum or funded payment is bounded by both operands. The checker follows those bounds through successive minima and caps. For example, a payment limited by a request, a policy limit and a budget leaves a nonnegative remainder.

```no_run
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(result.paid <= budget, result.paid <= requested, budget == result.paid + result.remaining)]
fn limited(budget: Ticks, requested: Ticks, daily: Ticks, policy: Ticks) -> Funding {
    let permitted = minimum(budget, policy);
    let allowed = minimum(permitted, daily);
    let paid = minimum(allowed, requested);
    let remaining = minus(budget, paid);
    Funding { paid, remaining }
}
```

For the same budget and denominator, a larger bounded prefix cannot receive less. Subtracting successive prefixes therefore yields nonnegative shares. Adjacent shares telescope to the full budget when the intervals cover a positive total exactly once.

```no_run
# fn main() {}
use bad_econ_core::{Ticks, proof::Funding, proven};
use bad_econ_core::model::prelude::*;

#[proven(available == result.paid + result.remaining, result.paid <= claim)]
fn settle(available: Ticks, claim: Ticks) -> Funding {
    let paid = funded(available, claim);
    let remaining = minus(available, paid);
    Funding { paid, remaining }
}
```

Returning a different amount from the one that was subtracted breaks the equation.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(available == result.paid + result.remaining)]
fn misdirect(available: Ticks, claim: Ticks) -> Funding {
    let paid = funded(available, claim);
    let remaining = minus(available, paid);
    Funding { paid: claim, remaining }
}
```

Even a balanced equation must show a plain subtraction is safe.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(available == result.paid + result.remaining)]
fn overdraw(available: Ticks, claim: Ticks) -> Funding {
    let remaining = minus(available, claim);
    Funding { paid: claim, remaining }
}
```

A prefix needs a bound on its weight.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(available == result.paid + result.remaining)]
fn split(available: Ticks, weight: Ticks, total: Ticks) -> Funding {
    let paid = prefix(weight, available, total);
    let remaining = minus(available, paid);
    Funding { paid, remaining }
}
```

The checker trusts the engine implementations of the tick primitives. `checked_add` and `checked_sub` establish their arithmetic identities on executions where no fault is raised. Payroll uses them to prove that gross pay equals net pay plus tax, employee charge and rounding reserve. Dynamic rates, thresholds and sums are still checked at execution. Unsupported operations or bounds stop compilation.

The checker compares the budget, denominator and order of the weights before accepting a difference of prefixes. Reversing the intervals can make a payment negative.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Allocation, proven};
# use bad_econ_core::model::prelude::*;
#[proven(result.before + result.share == result.through)]
fn reversed(first: Ticks, last: Ticks, amount: Ticks, total: Ticks) -> Allocation {
    let end = minimum(last, total);
    let start = minimum(first, end);
    let before = prefix(end, amount, total);
    let through = prefix(start, amount, total);
    let share = minus(through, before);
    Allocation { before, share, through }
}
```

## Household transfers and units

Regrouping balances each age band, female age band, recovering mother count, resident count and available home count separately. Births and deaths remain separate demographic operations.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced};
# use bad_econ_world::tables::ActorRow;
# use bad_econ_core::model::prelude::*;
#[balanced]
fn duplicate(host: &mut ActorRow, people: Ticks) {
    host.living_members += people;
}
```

One amount cannot serve as money and as a count of people, goods or homes in the same settlement, even when each side balances.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced};
# use bad_econ_world::tables::ActorRow;
# use bad_econ_core::model::prelude::*;
#[balanced]
fn confused(giver: &mut ActorRow, host: &mut ActorRow, amount: Ticks) {
    giver.cash -= amount;
    host.cash += amount;
    giver.living_members -= amount;
    host.living_members += amount;
}
```

## Ledger coverage

On a `#[table(ledger)]` table, a conserved column requires ledger write protection and cannot have a reset policy. The compiler checks the policies even through type aliases.

```compile_fail,E0080
# fn main() {}
# use bad_econ_core::{Ticks, table, policy::Conserved};
# use bad_econ_world::tables::Cash;
# use bad_econ_core::model::prelude::*;
type Held = Conserved<Cash>;

#[table(ledger)]
pub struct Wallet {
    #[policy(Held)]
    cash: Ticks,
}
```

```compile_fail,E0080
# fn main() {}
# use bad_econ_core::{Ticks, table, policy::{Conserved, Daily, Reset}};
# use bad_econ_world::tables::Cash;
# use bad_econ_core::model::prelude::*;
#[table(ledger)]
pub struct Wallet {
    #[policy(Conserved<Cash>)]
    #[policy(Reset<Daily>)]
    #[ledger]
    cash: Ticks,
}
```

A writable run of adjacent columns cannot include a ledger column.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, table};
# use bad_econ_core::model::prelude::*;
#[table]
pub struct Wallet {
    #[run(Funds, 2)]
    available: Ticks,
    #[ledger]
    escrow: Ticks,
}
```

## Pass order and crew writes

Both payroll paths use `#[transition]` systems. Each step requires the state produced by its predecessor. Only a complete plan can run. The pending arrears list becomes ordered through `line_up`, which schedules the sort for the list and key carried by the type.

```compile_fail,E0599
# fn main() {}
# use bad_econ_core::{play::Play, settlement::{Open, Pending, Plan}};
fn unfinished<M, L, K, F: FnOnce(&Play<'_>)>(
    day: &Play<'_>, plan: Plan<Open, Pending<M, L, K>, F>
) {
    plan.run(day);
}
```

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::{play::Play, settlement::{Open, Closed, Pending, Ordered, Plan}};
fn skip_sort<M, L, K, F: FnOnce(&Play<'_>), G: FnOnce(&Play<'_>)>(
    first: Plan<Open, Pending<M, L, K>, F>, last: Plan<Ordered<M, L, K>, Closed, G>
) {
    first.then(last);
}
```

In a `#[partitioned]` model, direct writes to the named row must use the current per-key parameter. This check covers the annotated row. Indirect accesses through other tables or references still depend on the engine's ownership rules.

```compile_fail
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{model, table::At};
# use bad_econ_world::tables::{Crew, CrewRow, Seat};
#[model(Crew)]
#[partitioned(crew, seat)]
fn overwrite(crew: &mut Crew, seat: At<Seat>) {
    crew.owed[At::<Seat>::new(0)] = crew.pay[seat];
}
```

Rebinding the key would let different threads overwrite the same seat.

```compile_fail
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{model, table::At};
# use bad_econ_world::tables::{Crew, CrewRow, Seat};
#[model(Crew)]
#[partitioned(crew, seat)]
fn redirect(crew: &mut Crew, seat: At<Seat>) {
    let seat = At::<Seat>::new(0);
    crew.owed[seat] = crew.pay[seat];
}
```

An ordinary system cannot be relabeled as a complete settlement. A transition declares its two states when the system is defined.

```compile_fail,E0277
# fn main() {}
# use bad_econ_core::{settlement::{Closed, Open, step}, system::System};
fn relabel(unrelated: impl System) {
    let _ = step::<Open, Closed>(unrelated);
}
```

## Static data

The build checks the material slots, output and retained value of built-in building recipes. It also pins the actor field count, inventory offsets and serialized record widths for checkpoint version 66. Restoring an external checkpoint still checks its version, lengths, profile and checksum.

## Arithmetic, production and time

`#[proven]` accepts `plus` when the sum fits a known tick bound or follows from the widths of the inputs. A product of two unsigned 32-bit quantities fits in a tick. For each nonzero rate, `capacity` bounds a whole batch count by the available resource divided by the rate. A zero rate consumes nothing and permits any 32-bit count. The smallest capacity limits production. Both materials and labor are charged using that same count.

```no_run
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(stock == result.remaining + result.paid, result.paid == count * rate)]
fn use_stock(stock: Ticks, rate: u32) -> Funding {
    let count = capacity(stock, rate);
    let paid = product(count, rate);
    let remaining = minus(stock, paid);
    Funding { paid, remaining }
}
```

Changing the rate after calculating capacity can overdraw the input.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(stock == result.remaining + result.paid)]
fn changed(stock: Ticks, rate: u32, other: u32) -> Funding {
    let count = capacity(stock, rate);
    let paid = product(count, other);
    let remaining = minus(stock, paid);
    Funding { paid, remaining }
}
```

A sum without headroom needs a fault check.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(result.paid == a + b)]
fn overflow(a: Ticks, b: Ticks) -> Funding {
    let paid = plus(a, b);
    Funding { paid, remaining: a }
}
```

The time budget for a new job splits into work, travel and remaining minutes. Research and cartage transfers have their own per-row minute equations. Crediting minutes on a different row would violate those equations.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced};
# use bad_econ_world::tables::{ActorRow, Employee};
# use bad_econ_core::model::prelude::*;
#[balanced]
fn lost_time(one: &mut ActorRow<Employee>, two: &mut ActorRow<Employee>, minutes: Ticks) {
    one.time -= minutes;
    two.research_minutes += minutes;
}
```

## Inductive checks

In the demographic loop each age band splits survivors plus arrivals into retained residents and departures. The next band receives the departures. The first band starts with zero arrivals, the last band sends nobody onward, and births enter the infant band. Summing the retained counts gives the new population before births. The same split handles the female counts. Mortality, fertility and the validity of the initial distribution depend on the simulation.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(survivors + arrivals == result.paid + result.remaining)]
fn drop_arrivals(survivors: u32, arrivals: u32) -> Funding {
    let people = widen(survivors);
    let leaving = widen(arrivals);
    let paid = minimum(leaving, people);
    let remaining = minus(people, paid);
    Funding { paid, remaining }
}
```

For research, `#[bitwise]` checks every valid input combination for one bit. The accepted operations act independently on each bit. The result must retain all existing bits and satisfy every declared subset relation.

```no_run
# fn main() {}
# use bad_econ_core::bitwise;
# use bad_econ_core::model::prelude::*;
#[value]
struct Discovery { known: u32, permitted: u32, adopted: u32 }

#[bitwise(adopted <= known, adopted <= permitted)]
fn progress(known: u32, permitted: u32, adopted: u32) -> Discovery {
    Discovery { known, permitted, adopted: adopted | (known & permitted) }
}
```

```compile_fail
# fn main() {}
# use bad_econ_core::bitwise;
# use bad_econ_core::model::prelude::*;
# #[value]
# struct Discovery { known: u32, permitted: u32, adopted: u32 }
#[bitwise(adopted <= known, adopted <= permitted)]
fn premature(known: u32, permitted: u32, adopted: u32) -> Discovery {
    Discovery { known, permitted, adopted: adopted | known }
}
```

## Closing the accounts

The per-good use entries on each actor must change by exactly the same amount as its aggregate use. The following transfer conserves the good but omits the aggregate.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, balanced, table::At};
# use bad_econ_world::tables::{ActorRow, EachGood};
# use bad_econ_core::model::prelude::*;
#[balanced]
fn incomplete_use(row: &mut ActorRow, good: At<EachGood>, amount: Ticks) {
    row.inventory[good] -= amount;
    row.goods_used[good] += amount;
}
```

The engine generates a single closing test for every scalar tick marked `#[commitment]`. Actor escrow, production in progress and wages due participate. The accounts pass requires the result of scheduling the shipment and ledger checks. A daily reset could hide an unsettled commitment.

```compile_fail,E0080
# fn main() {}
# use bad_econ_core::{Ticks, table, policy::{Daily, Reset}};
# use bad_econ_core::model::prelude::*;
#[table]
pub struct Order {
    #[commitment]
    #[policy(Reset<Daily>)]
    due: Ticks,
}
```

Payroll, withholding and spending accept rows with a restricted set of writable columns. The caller still establishes the actual actor kind.

```compile_fail,E0277
# fn main() {}
# use bad_econ_core::Ticks;
# use bad_econ_world::tables::{ActorRow, Employee};
# use bad_econ_core::model::prelude::*;
#[calculation]
fn wrong_access(row: &mut ActorRow<Employee>, value: Ticks) {
    row.pipeline = value;
}
```

## Market and shipment stages

The market plans link the purchase tally, delivery and payment passes to the sales pass. A grouped delivery list must be packed before it is consumed. The type of each step records the state of the list.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::{play::Play, settlement::{Open, Closed, ListedRows, PackedRows, Plan}};
fn skip_packing<L, F: FnOnce(&Play<'_>), G: FnOnce(&Play<'_>)>(
    start: Plan<Open, ListedRows<L>, F>, finish: Plan<PackedRows<L>, Closed, G>
) {
    start.then(finish);
}
```

Packed deliveries carry the unique parcel handle from the original row. An ordinary reference does not grant write access.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::table::{Ref, Unique};
# use bad_econ_world::tables::Actor;
fn grant(row: Ref<Actor>) -> Unique<Actor> {
    row
}
```

A road or rail dispatch moves a waiting consignment to an arrival date. Landing uses the current clock slot. The two kinds of slot cannot be interchanged.

```compile_fail,E0308
# fn main() {}
# use bad_econ_world::trade::{Arrival, Waiting};
fn reverse(waiting: Waiting) -> Arrival {
    waiting
}
```

## Static tally dependencies

`checked_series!` compares the declared connections with the direct tally parameters of each `#[dataflow]` system. Each channel is introduced by a single writer. The engine checks the resource types, the order of their consumption and duplicate writers while building an ordinary series. This applies to medical appointments and public finance. Runtime tracing still handles arbitrary table accesses, resources inside bundles and scenario-dependent schedules.

```no_run
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{checked_series, model, schedule::Series, tally::{Enter, Roll, Shares}};
# use bad_econ_world::tables::Actor;
struct Income;
impl Roll for Income {}

#[model(Actor)]
#[dataflow]
fn provision(mut income: Enter<Income>) {}

#[model(Actor)]
#[dataflow]
fn distribute(income: Shares<Income>) {}

fn plan() -> Series<()> {
    checked_series!(
        provision() => (funds: Enter<Income>),
        distribute(funds) => (),
    )
}
```

```compile_fail,E0119
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{checked_series, model, schedule::Series, tally::{Enter, Roll}};
# use bad_econ_world::tables::Actor;
# struct Income;
# impl Roll for Income {}
# #[model(Actor)]
# #[dataflow]
# fn provision(mut income: Enter<Income>) {}
fn duplicate_writer() -> Series<()> {
    checked_series!(
        provision() => (first: Enter<Income>),
        provision() => (second: Enter<Income>),
    )
}
```

```compile_fail,E0425
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{checked_series, model, schedule::Series, tally::{Enter, Roll, Shares}};
# use bad_econ_world::tables::Actor;
# struct Income;
# impl Roll for Income {}
# #[model(Actor)]
# #[dataflow]
# fn provision(mut income: Enter<Income>) {}
# #[model(Actor)]
# #[dataflow]
# fn distribute(income: Shares<Income>) {}
fn uninitialized() -> Series<()> {
    checked_series!(
        provision() => (funds: Enter<Income>),
        distribute(missing) => (),
    )
}
```

## Buyer and seller amounts

Counter sales, shipped receipts and seller proceeds use one invoice calculation. The quantity equals the input count and the amount equals that quantity times the unit price. The compiler rejects an invoice priced with a different input, even though both products fit. The reduction reads the filled quantity and price from the same invoice for both sides.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proven};
# use bad_econ_core::model::prelude::*;
# #[value]
# struct Invoice { quantity: Ticks, amount: Ticks }
#[proven(result.quantity == units, result.amount == result.quantity * price)]
fn wrong_price(units: u32, price: u32, other: u32) -> Invoice {
    let quantity = widen(units);
    let amount = product(units, other);
    Invoice { quantity, amount }
}
```

A household pays its own bill first and contributes to the remaining group bill from its spare cash. A shipped purchase pays the seller first and reserves delivery fees from the remainder. Both use the same bounded allocation. The compiler checks that the two portions sum to the charge and that the charge fits the balance. If the requested amounts exceed the available cash, the GPU signals an unsettled commitment.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Allocation, proven};
# use bad_econ_core::model::prelude::*;
#[proven(result.through <= cash)]
fn double_spend(cash: Ticks, bill: Ticks, fee: Ticks, control: &mut [u32]) -> Allocation {
    let before = minimum(bill, cash);
    let share = minimum(fee, cash);
    let through = checked_add(before, share, control);
    Allocation { before, through, share }
}
```

## Wage reservations

A shift price is the product of minutes and wages per minute. It may need all 64 bits. The hiring calculation limits the requested count by openings and by the number of shifts the employer can pay for. A zero price leaves only the shift and opening limits. The compiler requires evidence that a wide price multiplied by a count fits the available cash. It also checks the remaining cash and slots and ties work minutes to the same count.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proof::Funding, proven};
# use bad_econ_core::model::prelude::*;
#[proven(cash == result.remaining + result.paid)]
fn unbounded(cash: Ticks, minutes: u32, wage: u32, requested: u32) -> Funding {
    let price = product(minutes, wage);
    let paid = scaled(requested, price);
    let remaining = minus(cash, paid);
    Funding { paid, remaining }
}
```

## Coverage of invoice runs

An `Exchange` binds the matched list, invoice list, seller rows and accounts. Its single-use book is dense and sorted by buyer key. The issuing system writes one slot per match at the same index. The six words are the buyer, seller, filled units, price, units used and order count. A partial fill contributes only the filled units. Excluding self-delivery zeros the units before issue. An invalid coordinate or quantity raises a fault and assigns a sentinel buyer. A cleared padding slot has no membership flag.

The host checks both account ranges, the size of the invoice buffer and the two-word tally offsets. A direct buyer is the key plus a fixed offset. For a directory lookup, the first row of **each source key** reserves its destination account atomically. Different source keys therefore cannot silently coalesce into one buyer or revisit an earlier account. A missing link or a decreasing key faults the day. Unused keys need no invoice.

For a successful batch, take any occupied invoice position and walk left through equal buyer keys. This reaches exactly one leader. The leader advances until the first unequal key or the end of the book. It includes the original position once. Different leaders have disjoint half-open ranges. Workgroup boundaries have no effect because each leader searches the entire list. The shared and individual paths each run this traversal on their own books.

At each step the same `posting` computes the increment of the buyer charge and the contribution to the seller tally. The seller index comes from that invoice. The compiler checks the following inductive step, starting from zero. The two sums are equal after any number of steps because each increment is equal. The seller pass reads each completed tally once. These statements concern the charge and receipt supplied to the application. The application must post them to the intended accounts. The daily audit still checks what reached the ledgers.

```no_run
# fn main() {}
# use bad_econ_core::{Ticks, proven};
# use bad_econ_core::storage::flags::KernelFaults;
# use bad_econ_core::model::prelude::*;
# #[value]
# struct Entry { charge: Ticks, proceeds: Ticks }
#[proven(result.charge == prior + result.proceeds, result.proceeds == units * price)]
fn include(prior: Ticks, units: u32, price: u32, faults: &mut KernelFaults) -> Entry {
    let proceeds = product(units, price);
    let charge = accumulate(prior, proceeds, faults);
    Entry { charge, proceeds }
}
```

Adding the same invoice twice to the charge breaks the induction.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proven};
# use bad_econ_core::storage::flags::KernelFaults;
# use bad_econ_core::model::prelude::*;
# #[value]
# struct Entry { charge: Ticks, proceeds: Ticks }
#[proven(result.charge == prior + result.proceeds, result.proceeds == units * price)]
fn duplicate(prior: Ticks, units: u32, price: u32, faults: &mut KernelFaults) -> Entry {
    let proceeds = product(units, price);
    let once = accumulate(prior, proceeds, faults);
    let charge = accumulate(once, proceeds, faults);
    Entry { charge, proceeds }
}
```

## Bounds on cash and stock

Let `M = 2^32 − 1`. At most `M` invoices contribute at most `M` units each. The total quantity is at most `M²`, and each price product is also at most `M²`. The worst case for money is `M³`, which exceeds 64 bits. Even two maximal products overflow. The buyer fold accumulates faults with the sum and withholds an overflowing run. The seller tally checks both words and the carry. The GPU also checks seller units, usage and orders against the 32-bit fields that consume them. The freight manifest sums in 64 bits and checks the narrowing step.

The following unchecked addition has the same symbolic equality as the valid example above, but lacks a bound.

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, proven};
# use bad_econ_core::model::prelude::*;
# #[value]
# struct Entry { charge: Ticks, proceeds: Ticks }
#[proven(result.charge == prior + result.proceeds, result.proceeds == units * price)]
fn wrap(prior: Ticks, units: u32, price: u32) -> Entry {
    let proceeds = product(units, price);
    let charge = plus(prior, proceeds);
    Entry { charge, proceeds }
}
```

For an audited state, one account's cash is at most the checked initial cash total. Transfers between distinct accounts cannot raise a recipient above that total when the debit is funded. The individual and pooled paths cap each withdrawal by available cash and flag any shortfall. Household payment checks both lane-local sums and carries between lanes. A 32-lane plane splits each payment into pieces of 27, 27 and 10 bits. Each piece sums to less than 2³². The first two sums reconstruct a lower subtotal of fewer than 60 bits. The high sum must fit in the remaining space shifted right by 54 bits. The same check covers the cash, estimated cost and available funds pooled for a purchase. A basket buys at most its wanted quantity and its payable portion costs at most the remaining cash. The unit price is bounded by the maximum invoice price because it is a weighted average of nonnegative prices, rounded down with a floor of one.

For each good, cumulative availability is opening units plus production and household output. A sale removes at most the seller's holdings. Booking, dispatch and delivery change the location of those units. Production can grow over time, so a fixed scenario size alone gives no lifetime bound. The table posting methods check each addition and subtraction, including inventory, stock, shipment slots and transit. The audit checks the totals even on days without a full report. A fault invalidates the entire day, including earlier successful stores.

## Consuming a charge or receipt

The system macro requires one direct use of the collected amount at the top level of the leader body or the seller pass. The binding cannot escape into a helper, be rebound or be read twice. It can supply a posting method, a constructor or a record field.

```no_run
# fn main() {}
# use bad_econ_core::{Ticks, table, model, list::{List, Listed}, operator::Trade, settlement::{Exchange, Invoice, Invoiced, Receipts, Issued, Paid}};
# use bad_econ_world::host::Control;
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Account { paid: Ticks, earned: Ticks }
# struct Trades;
# impl List for Trades { type Row = Trade; }
# struct Bills;
# impl List for Bills { type Row = Invoice; }
# impl Exchange for Bills { type Source = Trades; type Seller = Account; type Account = Account; }
#[model(Listed<Bills>)]
#[transition(Issued<Bills> -> Paid<Bills>)]
fn pay(port: Invoiced<Bills>, accounts: Accounts, mut control: Control) {
    let run = port.collect(&mut control.words);
    if run.leads() {
        let mut account = accounts.claim(run.account());
        account.set_paid(run.amount());
    }
}

#[model(Account)]
fn receive(account: &mut Account, port: Receipts<Bills>) {
    let sale = port.collect();
    account.earned = sale.amount();
}
```

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, table, model, list::{List, Listed}, operator::Trade, settlement::{Exchange, Invoice, Invoiced, Receipts, Issued, Paid}};
# use bad_econ_world::host::Control;
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Account { paid: Ticks, earned: Ticks }
# struct Trades;
# impl List for Trades { type Row = Trade; }
# struct Bills;
# impl List for Bills { type Row = Invoice; }
# impl Exchange for Bills { type Source = Trades; type Seller = Account; type Account = Account; }
#[model(Listed<Bills>)]
#[transition(Issued<Bills> -> Paid<Bills>)]
fn pay(port: Invoiced<Bills>, accounts: Accounts, mut control: Control) {
    let run = port.collect(&mut control.words);
    if run.leads() {
        let mut account = accounts.claim(run.account());
        account.set_paid(run.amount());
        account.set_paid(run.amount());
    }
}
```

```compile_fail
# fn main() {}
# use bad_econ_core::{Ticks, table, model, list::{List, Listed}, operator::Trade, settlement::{Exchange, Invoice, Invoiced, Receipts, Issued, Paid}};
# use bad_econ_world::host::Control;
# use bad_econ_core::model::prelude::*;
# #[table]
# pub struct Account { paid: Ticks, earned: Ticks }
# struct Trades;
# impl List for Trades { type Row = Trade; }
# struct Bills;
# impl List for Bills { type Row = Invoice; }
# impl Exchange for Bills { type Source = Trades; type Seller = Account; type Account = Account; }
#[model(Account)]
fn receive(account: &mut Account, port: Receipts<Bills>) {
    let sale = port.collect();
    if sale.units() > 0 {
        account.earned = sale.amount();
    }
}
```

## Settling a batch of markets

A market cannot use another market's seller pass.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::{settlement::{Exchange, Issue, Sales}, system::System};
fn crossed<A: Exchange, B: Exchange, I: System, S: System>(
    issue: Issue<A, I>, sales: Sales<B, S>,
) {
    let _batch = issue.pair(sales);
}
```

Pairing consumes the issuing pass. Execution consumes the batch and its trade books. The engine checks for repeated plays before dispatch and marks each play as issued for that exchange. A failed inspection leaves the play spent. Recovery starts from the simulation's rollback boundary. Repeating the matching process can produce a new book. Copying the raw input buffer grants no right to settle it.

```compile_fail,E0382
# fn main() {}
# use bad_econ_core::{settlement::{Exchange, Issue, Sales}, system::System};
fn replay<E: Exchange, I: System, S: System>(
    issue: Issue<E, I>, first: Sales<E, S>, second: Sales<E, S>,
) {
    let _batch = issue.pair(first);
    let _again = issue.pair(second);
}
```

The issuer has to post exactly once in an unconditional statement. A second call would overwrite a matched slot.

```compile_fail
# fn main() {}
# use bad_econ_core::{model, list::{List, Listed}, operator::Trade, settlement::{Exchange, Invoice, Invoiced, Issuer, Receipts, Issued, Paid}, system::RowId};
# use bad_econ_world::{host::Control, tables::Actor};
# use bad_econ_core::model::prelude::*;
# struct Trades;
# impl List for Trades { type Row = Trade; }
# struct Bills;
# impl List for Bills { type Row = Invoice; }
# impl Exchange for Bills { type Source = Trades; type Seller = Actor; type Account = Actor; }
#[model(Listed<Trades>)]
fn duplicate(matched: bad_econ_core::settlement::Matched<Bills>, mut port: Issuer<Bills>, mut control: Control) {
    let first = matched.direct(&mut control.words);
    let again = matched.direct(&mut control.words);
    port.issue(first, 10, 0, 1, &mut control.words);
    port.issue(again, 10, 0, 1, &mut control.words);
}
```

Each seller row collects its own totals unconditionally.

```compile_fail
# fn main() {}
# use bad_econ_core::{model, list::{List, Listed}, operator::Trade, settlement::{Exchange, Invoice, Invoiced, Issuer, Receipts, Issued, Paid}, system::RowId};
# use bad_econ_world::{host::Control, tables::Actor};
# use bad_econ_core::model::prelude::*;
# struct Trades;
# impl List for Trades { type Row = Trade; }
# struct Bills;
# impl List for Bills { type Row = Invoice; }
# impl Exchange for Bills { type Source = Trades; type Seller = Actor; type Account = Actor; }
#[model(Actor)]
fn skip(id: RowId, port: Receipts<Bills>) {
    if id.row > 0 {
        let sale = port.collect();
    }
}
```

Only the leading invoice in each run may process the buyer's account. The compiler requires the guard and checks that the invoice port, the iteration list and the issued market agree.

```compile_fail
# fn main() {}
# use bad_econ_core::{model, list::{List, Listed}, operator::Trade, settlement::{Exchange, Invoice, Invoiced, Issuer, Receipts, Issued, Paid}, system::RowId};
# use bad_econ_world::{host::Control, tables::Actor};
# use bad_econ_core::model::prelude::*;
# struct Trades;
# impl List for Trades { type Row = Trade; }
# struct Bills;
# impl List for Bills { type Row = Invoice; }
# impl Exchange for Bills { type Source = Trades; type Seller = Actor; type Account = Actor; }
#[model(Listed<Bills>)]
#[transition(Issued<Bills> -> Paid<Bills>)]
fn unguarded(port: Invoiced<Bills>, mut control: Control) {
    let run = port.collect(&mut control.words);
    let account = run.account();
}
```

## Ownership of cleared trades

Moving a book to another play consumes it. The same book cannot fund a second submission.

```compile_fail,E0382
# fn main() {}
# use bad_econ_core::operator::MatchedTrades;
fn replay(book: MatchedTrades, submit: impl Fn(MatchedTrades)) {
    submit(book);
    submit(book);
}
```

An ordinary copy of a stream lacks the authority to pay.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::{operator::MatchedTrades, stream::StreamStore};
fn forged(rows: StreamStore) -> MatchedTrades {
    rows
}
```

An invoice cannot substitute for the current order.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::settlement::{Exchange, Invoice, Issuer};
fn fabricated<E: Exchange>(port: &mut Issuer<E>, invoice: Invoice, control: &mut [u32]) {
    port.issue(invoice, 10, 0, 1, control);
}
```

Shared checkout starts with a collective pass. The engine supplies the participating plays and the plan consumes them together.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::settlement::{Collective, Exchange, Issued, Paid, Plan};
fn partial<'p, 'w, E: Exchange, F>(
    single: Plan<Issued<E>, Paid<E>, F>,
) -> Plan<Collective<'p, 'w, Issued<E>>, Paid<E>, F> {
    single
}
```

## Accounts and row ownership

Only the engine can directly turn a row reference into an ownership token. Systems use `claim_at` for a data-dependent row. Both `claim_at` and `claim` check the row against the destination table. Overlay operations keep their existing semantics outside the overlay.

```compile_fail,E0624
# fn main() {}
# use bad_econ_core::table::{Ref, Unique};
# use bad_econ_world::tables::Actor;
fn unchecked(row: Ref<Actor>) -> Unique<Actor> {
    Unique::<Actor>::assume(row)
}
```

For dealer sales the engine looks up the matched buyer key in a `Directory`. The column must contain unique references to the exchange's account type. The caller cannot supply a different account for a particular trade.

```compile_fail,E0308
# fn main() {}
# use bad_econ_core::{settlement::{Exchange, Matched}, table::Unique};
fn redirect<E: Exchange>(trade: Matched<E>, other: Unique<E::Account>, control: &mut [u32]) {
    let _order = trade.through(other, control);
}
```

```compile_fail,E0271
# fn main() {}
# use bad_econ_core::{settlement::{Directory, Exchange, Matched}, table::{ColumnMarker, Ref}};
fn ordinary<E: Exchange, C: ColumnMarker<Value = Ref<E::Account>>>(
    trade: Matched<E>, directory: &Directory<C>, control: &mut [u32],
) {
    let _order = trade.through(directory, control);
}
```

The buyer account, invoice range, quantities and money totals are read-only. The engine exposes the same read-only interface for the seller's receipt.

```compile_fail,E0616
# fn main() {}
# use bad_econ_core::settlement::BuyerRun;
# use bad_econ_world::tables::Actor;
fn redirect(mut group: BuyerRun<Actor>) {
    group.buyer = 0;
}
```

```compile_fail,E0616
# fn main() {}
# use bad_econ_core::settlement::Sale;
# use bad_econ_world::tables::Actor;
fn inflate(mut sale: Sale<Actor>) {
    sale.units = 99;
}
```

## Which writes need ownership marks

For a single lane and partition, direct row iteration gives distinct rows. A fixed, validated origin preserves that property. In a per-key system the compiler can also certify writes indexed by the current key of the sole named row. The pair of row and key then identifies a distinct cell. The macro rejects a second parameter of the same row type. The planner also counts the actual table bindings, so an alias or bundle that supplies another view forces cell checks.

```no_run
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{model, table::At};
# use bad_econ_world::tables::{Crew, CrewRow, Seat};
#[model(Crew)]
#[partitioned(crew, seat)]
fn assign(crew: &mut Crew, seat: At<Seat>) {
    crew.owed[seat] = crew.pay[seat];
}
```

```compile_fail
# fn main() {}
# use bad_econ_core::model::prelude::*;
# use bad_econ_core::{model, table::At};
# use bad_econ_world::tables::{Crew, CrewRow, Seat};
#[model(Crew)]
#[partitioned(crew, seat)]
fn alias(crew: &mut Crew, other: &mut Crew, seat: At<Seat>) {
    crew.owed[seat] = crew.pay[seat];
    other.owed[At::<Seat>::new(0)] = crew.pay[seat];
}
```

Multiple lanes, multiple partitions, unproved key selections and data-dependent destinations retain collision checks. When an indirect write can compete with a direct one, both use the same marks. Adjacent column runs reserve consecutive strips. Tables sharing storage have distinct ranges in a single reusable buffer. The writer identifier includes the partition and lane. The planner clears the buffer before identifiers could wrap. A competing writer raises `DoubleClaim` and skips the store.

`claim_row` reserves an entire logical row when tracing proves that all writes to that table in the launch request whole rows. One successful atomic claim then covers its keys, columns and sparse storage. Wallet updates, household transfers and buyer postings use this path. Ordinary `claim_at` and mixed launches use cell marks, so independent fields of a row remain writable by different threads. No caller may use the whole-row reservation of one table to bypass the checks on another table.

Thread coordinates can be copied and edited. They identify a row for a checked claim but cannot confer ownership.

```compile_fail,E0599
# fn main() {}
# use bad_econ_core::model::backend::bad_econ_compute::system::Members;
# use bad_econ_core::table::{Ref, Unique};
# use bad_econ_world::tables::Actor;
fn forged(members: &Members) -> Unique<Actor> {
    Unique::<Actor>::held_by(members)
}
```

## What still depends on execution

The proof assumes valid initial balances, representable arithmetic and correct runtime keys. The scheduler checks the types and order of the paired passes. Actual row membership, directory uniqueness, dispatch success, arithmetic faults and indirect collisions still depend on execution. The simulation checks totals, shipment state and arithmetic faults on the GPU. Daily audit and rollback remain enabled.

Run `cargo test --release --locked -p bad_econ_world --doc` to compile these examples.
