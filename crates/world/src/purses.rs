mod cohorts;
mod family;
mod forecast;
mod heating;
mod partition;
mod savings;
pub use cohorts::{Meals, Restock};
pub use family::FamilyBudget;
pub use forecast::{FuelPrices, Outlook};
pub use heating::{Fire, Heating};
pub use partition::Departure;
pub use savings::SavingsPlan;

use crate::{
    hardship::{COLD, HUNGER, Ordeal},
    kinds::{Kind, KindExpand},
    tables::{
        Actor, ActorRow, ActorView, Actors, CrewView, Profiles, Purse, PurseMirror, PurseRow,
        PurseView, Purses, Rank, purse,
    },
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    storage::{
        codes::Code,
        layout::LOW_WORD,
        words::{
            Ticks, minimum, narrowed, native, plus, positive, quotient, quotient_up, times, zero,
        },
    },
};
use bad_econ_core::{
    bundle,
    groups::{Layer, Portrait, Shape, Split, Spread, picked, turnout},
    list::{List, Listing, Packed},
    play::Play,
    record, system,
    system::{Draw, Purpose, RowId},
    table::{At, ColumnMarker, Extents, Mirror, Reading, Reads, Ref, Table, TableName, Unique},
    world::{Plot, Store, TableShape, Version, World as CoreWorld},
};
use bad_econ_domain::{
    BAND_WORDS, CASH_WORDS, HOUSEHOLD_BANDS, PURSE_WORDS, Scenario, State, TRIAL_WORDS, TRIALS,
    codes::word_codes,
};
use cubecl::prelude::*;

pub const HOUSEHOLD_CASH: Portrait = Portrait {
    shape: Shape::ManyPoor,
    layers: Rank::ALL,
};

const _: () = assert!(HOUSEHOLD_CASH.words() == CASH_WORDS);
const _: () = assert!(HOUSEHOLD_BANDS == Rank::ALL as usize + 1);

const PRICE_DRIFT: u64 = 3;

struct Fortunes;

impl Purpose for Fortunes {
    const NAME: &'static str = "fortunes";
}

#[bundle]
pub struct Wallets {
    purses: ComptimeOption<Purses>,
    draw: Draw<Fortunes>,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct PurchaseDraw {
    pub savings: u32,
    pub spending: u32,
}

#[bundle]
pub struct Means {
    purses: ComptimeOption<Purses<Reading>>,
    draw: Draw<Fortunes>,
}

#[cube]
fn stored<A>(purse: &PurseView<A>) -> Spread
where
    A: Reads<purse::broke>
        + Reads<purse::members>
        + Reads<purse::amount>
        + Reads<purse::height>
        + 'static,
{
    let mut spread = Spread::resuming(purse.broke(), comptime!(HOUSEHOLD_CASH));
    for rank in 0..comptime!(Rank::ALL) {
        let at = At::<Rank>::new(rank);
        spread.restore(&Layer {
            members: purse.members(at),
            amount: native(purse.amount(at)),
            height: purse.height(at),
        });
    }
    spread
}

#[cube]
fn store(purse: &mut PurseRow, spread: &Spread) {
    purse.set_broke(spread.broke());
    for rank in 0..comptime!(Rank::ALL) {
        let at = At::<Rank>::new(rank);
        let layer = spread.band(rank + 1);
        purse.set_members(at, layer.members);
        purse.set_amount(at, narrowed(layer.amount));
        purse.set_height(at, layer.height);
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leavers {
    Anybody = 0,
    Poorest = 1,
    Jobless = 2,
    Wealthiest = 3,
}
}

#[derive(CubeType)]
pub struct Fortune {
    pub spread: ComptimeOption<Spread>,
    household: u32,
    people: u32,
    cash: u64,
    lot: u32,
}

#[cube]
impl Wallets {
    fn claim(purses: &Purses, household: u32) -> PurseRow {
        purses.claim_row(Ref::<Purse>::new(household))
    }

    pub fn open(&self, household: &ActorView) -> Fortune {
        self.open_drawn(household, self.draw.word(0))
    }

    fn open_drawn(&self, household: &ActorView, draw: u32) -> Fortune {
        let row = household.id().row();
        let people = household.living_members().extract(LOW_WORD);
        let cash = native(household.cash());
        let lot = draw ^ mix(row);
        let unit = u64::cast_from(max(household.food_price().extract(LOW_WORD), 1));
        let spread = #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut spread = stored(&Self::claim(purses, row).view());
                spread.settle(people, cash, unit, lot);
                spread.compact();
                ComptimeOption::new_Some(spread)
            }
            ComptimeOption::None => ComptimeOption::new_None(),
        };
        Fortune {
            spread,
            household: row,
            people,
            cash,
            lot: mix(lot + 1),
        }
    }

    pub fn look(&self, household: &ActorView) -> Fortune {
        let row = household.id().row();
        let spread = #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                ComptimeOption::new_Some(stored(&Self::claim(purses, row).view()))
            }
            ComptimeOption::None => ComptimeOption::new_None(),
        };
        Fortune {
            spread,
            household: row,
            people: household.living_members().extract(LOW_WORD),
            cash: native(household.cash()),
            lot: self.draw.word(2) ^ mix(row),
        }
    }

    pub fn wages(&self, household: &ActorView, crew: &CrewView, received: Ticks) {
        #[comptime]
        if let ComptimeOption::Some(purses) = &self.purses {
            let fortune = self.open(household);
            #[comptime]
            if let ComptimeOption::Some(cash) = &fortune.spread {
                let mut purse = Self::claim(purses, household.id().row());
                cohorts::pay(&mut purse, household, cash, crew, received);
            }
        }
    }

    pub fn observe(&self, household: &ActorView, jobs: u32) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household.id().row());
                let fortune = self.open(household);
                #[comptime]
                if let ComptimeOption::Some(cash) = &fortune.spread {
                    let mut bands = cohorts::Cohorts::aligned(&purse.view(), cash);
                    bands.balance(household, jobs);
                    bands.store(&mut purse);
                    store(&mut purse, cash);
                }
            }
            ComptimeOption::None => (),
        }
    }

    pub fn supported(&self, fortune: &Fortune, budget: &FamilyBudget) -> u32 {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let purse = Self::claim(purses, fortune.household);
                #[comptime]
                match &fortune.spread {
                    ComptimeOption::Some(cash) => budget.supported(&purse.view(), fortune, cash),
                    ComptimeOption::None => 0u32.runtime(),
                }
            }
            ComptimeOption::None => {
                select(budget.covered(narrowed(fortune.cash)), fortune.people, 0)
            }
        }
    }

    pub fn relief(
        &self,
        fortune: &Fortune,
        target: Ticks,
        stock: Ticks,
        price: Ticks,
        heating: Ticks,
        control: &mut [u32],
    ) -> Ticks {
        let food = positive(target, stock);
        let cost = times(food, price.extract(LOW_WORD)).record(control);
        let bill = plus(cost, heating).record(control);
        let mut claim = fortune.missing(bill, price);
        #[comptime]
        if let ComptimeOption::Some(purses) = &self.purses {
            #[comptime]
            if let ComptimeOption::Some(cash) = &fortune.spread {
                let purse = Self::claim(purses, fortune.household);
                let bands = cohorts::Cohorts::aligned(&purse.view(), cash);
                let held = bands.total().bread;
                let mut missing = zero();
                for rank in 0..comptime!(cohorts::BANDS) {
                    let band = bands.get(rank);
                    let wanted = cohorts::portion(native(target), band.people, fortune.people);
                    let incoming = cohorts::portion(
                        native(stock) - min(held, native(stock)),
                        band.people,
                        fortune.people,
                    );
                    let bread = wanted - min(wanted, band.bread + incoming);
                    let fuel = cohorts::portion(native(heating), band.people, fortune.people);
                    let cost = times(narrowed(bread), price.extract(LOW_WORD)).record(control);
                    let each = quotient_up(
                        native(plus(cost, narrowed(fuel)).record(control)),
                        u64::cast_from(max(band.people, 1)),
                    );
                    let poor = cash
                        .band(rank)
                        .part(
                            each,
                            mix(fortune.lot + rank),
                            comptime!(HOUSEHOLD_CASH.shape),
                        )
                        .poorer;
                    let due = each * u64::cast_from(poor.members);
                    missing = plus(missing, narrowed(due - min(poor.amount, due))).record(control);
                }
                claim = select(fortune.people > 1, missing, claim);
            }
        }
        claim
    }

    pub fn eat(&self, household: &ActorView, stock: Ticks, meals: &Meals) -> Ticks {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household.id().row());
                narrowed(meals.eat(&mut purse, native(stock)))
            }
            ComptimeOption::None => narrowed(meals.served(native(stock))),
        }
    }

    pub fn gather_firewood(&self, household: &ActorView, gathered: Ticks, days: u32) {
        #[comptime]
        if let ComptimeOption::Some(purses) = &self.purses {
            if native(gathered) > 0 {
                let mut purse = Self::claim(purses, household.id().row());
                let people = max(native(household.living_members()), 1);
                let target = quotient(
                    native(household.heating_need()) * u64::cast_from(days),
                    people,
                );
                heating::gather(&mut purse, native(gathered), target, people);
            }
        }
    }

    pub fn heat(&self, household: u32, coal: Ticks, wood: Ticks, heating: &Heating) -> Fire {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household);
                heating.serve(&mut purse, native(coal), native(wood))
            }
            ComptimeOption::None => heating.burn(native(coal), native(wood), 1),
        }
    }

    pub fn hunger(
        &self,
        household: u32,
        need: u32,
        eaten: u32,
        recovery: u32,
        seed: u32,
    ) -> Ordeal {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household);
                cohorts::exposure(&mut purse, need, eaten, recovery, seed, comptime!(HUNGER))
            }
            ComptimeOption::None => Ordeal::none(),
        }
    }

    pub fn cold(
        &self,
        household: u32,
        need: u32,
        supplied: u32,
        recovery: u32,
        seed: u32,
    ) -> Ordeal {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household);
                cohorts::exposure(&mut purse, need, supplied, recovery, seed, comptime!(COLD))
            }
            ComptimeOption::None => Ordeal::none(),
        }
    }

    pub fn mourn(&self, household: u32, trial: u32, dead: u32, others: u32, living: u32) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household);
                cohorts::mourn(&mut purse, trial, dead, others, living);
            }
            ComptimeOption::None => (),
        }
    }

    pub fn transfer(
        &self,
        giver: &mut ActorRow,
        host: &mut ActorRow,
        people: u32,
        leavers: Code<Leavers>,
        lot: u32,
    ) -> Departure {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let row = giver.id().row();
                let mut from = Self::claim(purses, row);
                let mut to = Self::claim(purses, host.id().row());
                partition::transfer(giver, host, &mut from, &mut to, people, leavers, lot)
            }
            ComptimeOption::None => Departure::empty(),
        }
    }

    pub fn close(&self, fortune: &Fortune) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) =>
            {
                #[comptime]
                match &fortune.spread {
                    ComptimeOption::Some(spread) => {
                        let mut purse = Self::claim(purses, fortune.household);
                        cohorts::realign(&mut purse, spread);
                        store(&mut purse, spread);
                    }
                    ComptimeOption::None => (),
                }
            }
            ComptimeOption::None => (),
        }
    }

    pub fn savings_units(&self, row: u32, plan: &SavingsPlan, price: u64) -> Ticks {
        #[comptime]
        match &self.purses {
            ComptimeOption::None => narrowed(u64::MAX),
            ComptimeOption::Some(purses) => {
                let purse = Self::claim(purses, row);
                let cash = stored(&purse.view());
                let lot = self.draw.word(2) ^ mix(row);
                plan.orders(&purse.view(), &cash, price, lot).savers.units
            }
        }
    }

    pub fn purchase_draw(&self) -> PurchaseDraw {
        PurchaseDraw {
            savings: self.draw.word(2),
            spending: self.draw.word(3),
        }
    }

    pub fn spend_savings(&self, row: u32, plan: &SavingsPlan, good: u32, units: u32, price: u64) {
        self.spend_drawn(row, plan, good, units, price, self.purchase_draw());
    }

    pub fn spend_drawn(
        &self,
        row: u32,
        plan: &SavingsPlan,
        good: u32,
        units: u32,
        price: u64,
        draw: PurchaseDraw,
    ) {
        #[comptime]
        if let ComptimeOption::Some(purses) = &self.purses {
            let mut purse = Self::claim(purses, row);
            let cash = stored(&purse.view());
            let lot = draw.savings ^ mix(row);
            let orders = plan.orders(&purse.view(), &cash, price, lot);
            orders.settle(&mut purse, &cash, good, units, price, lot);
        }
    }

    pub fn sell_to_some(
        &self,
        household: &ActorView,
        good: u32,
        restock: &Restock,
        units: u32,
        price: u64,
    ) {
        self.sell_drawn(household, good, restock, units, price, self.purchase_draw());
    }

    pub fn sell_drawn(
        &self,
        household: &ActorView,
        good: u32,
        restock: &Restock,
        units: u32,
        price: u64,
        draw: PurchaseDraw,
    ) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let row = household.id().row();
                let people = household.living_members().extract(LOW_WORD);
                let apart = units < people;
                let basic = good == crate::kinds::good_word(bad_econ_domain::Good::Bread)
                    || good == crate::kinds::good_word(bad_econ_domain::Good::Coal)
                    || good == crate::kinds::good_word(bad_econ_domain::Good::Wood);
                if row < purses.count() && people > 0 && (apart || basic) {
                    let mut purse = Self::claim(purses, row);
                    let mut spread = stored(&purse.view());
                    let lot = mix(draw.spending ^ mix(row) ^ u32::cast_from(price));
                    if basic {
                        restock.deliver(
                            &mut purse,
                            &spread,
                            good,
                            units,
                            price,
                            draw.savings ^ mix(row),
                        );
                    } else {
                        spread.sell(units, price, price, lot);
                        cohorts::realign(&mut purse, &spread);
                        store(&mut purse, &spread);
                    }
                }
            }
            ComptimeOption::None => (),
        }
    }

    pub fn record(&self, household: &ActorView) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                if household.id().row() < purses.count() {
                    self.close(&self.open(household));
                }
            }
            ComptimeOption::None => (),
        }
    }
}

#[record]
pub struct Debit {
    household: Unique<Actor>,
}

struct Debits;

impl List for Debits {
    type Row = Debit;
}

#[system(over = Actor)]
fn balance_wallets(
    actor: ActorRow,
    profiles: Profiles<Reading>,
    purses: Purses,
    mut debits: Listing<Debits>,
) {
    let row = actor.id().row();
    if row < purses.count() && profiles.at(Ref::beside(actor.id())).kind().is_household() {
        let mut purse = purses.claim_row(Ref::<Purse>::new(row));
        let mut spread = stored(&purse.view());
        let held = spread.amount();
        let cash = native(actor.cash());
        if held > cash || spread.members() != actor.living_members().extract(LOW_WORD) {
            debits.list(Debit {
                household: actor.own(),
            });
        } else {
            if cash > held {
                spread.gain(cash - held);
            }
            spread.compact();
            cohorts::realign(&mut purse, &spread);
            store(&mut purse, &spread);
        }
    }
}

#[system(over = Listed<Packed<Debits>>)]
fn settle_wallet(id: RowId, debits: Packed<Debits>, actors: Actors, wallets: Wallets) {
    if id.row < debits.count() {
        let household = debits.at(id.row).household;
        let draw = wallets.draw.for_subject(household.row(), 0);
        wallets.close(&wallets.open_drawn(&actors.at(household.target()), draw));
    }
}

pub fn settle_wallets(world: &CoreWorld, day: &Play<'_>) {
    world.tables.get(Purse::NAME).into_iter().for_each(|_| {
        day.run(balance_wallets).pack::<Debits>().run(settle_wallet);
    });
}

#[cube]
impl Means {
    pub fn departure(&self, row: u32, people: u32, leavers: Code<Leavers>, lot: u32) -> Departure {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                partition::preview(&purses.at(Ref::<Purse>::new(row)), people, leavers, lot)
            }
            ComptimeOption::None => Departure::empty(),
        }
    }

    pub fn bread_needed(&self, row: u32, target: Ticks, held: Ticks) -> Ticks {
        self.order(
            row,
            crate::kinds::good_word(bad_econ_domain::Good::Bread),
            &Restock {
                target,
                cycle: zero(),
            },
            held,
            0,
        )
        .units
    }

    pub fn purchase_lot(&self) -> u32 {
        self.draw.word(2)
    }

    pub fn order(&self, row: u32, good: u32, order: &Restock, held: Ticks, price: u32) -> Budget {
        self.order_drawn(row, good, order, held, price, self.purchase_lot())
    }

    pub fn order_drawn(
        &self,
        row: u32,
        good: u32,
        order: &Restock,
        held: Ticks,
        price: u32,
        lot: u32,
    ) -> Budget {
        #[comptime]
        match &self.purses {
            ComptimeOption::None => Budget {
                units: narrowed(Restock::units(
                    good,
                    native(positive(order.target, held)),
                    1,
                )),
                power: narrowed(u64::MAX),
            },
            ComptimeOption::Some(purses) => {
                let purse = purses.at(Ref::<Purse>::new(row));
                order.order(&purse, good, native(held), price, lot ^ mix(row))
            }
        }
    }

    pub fn outlook(
        &self,
        household: &ActorView,
        fortune: &Fortune,
        plan: &SavingsPlan,
        heating: &Heating,
        prices: &FuelPrices,
    ) -> Outlook {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let purse = purses.at(Ref::<Purse>::new(fortune.household));
                forecast::forecast(household, &purse, fortune, plan, heating, prices)
            }
            ComptimeOption::None => forecast::single(household, fortune, plan, heating, prices),
        }
    }

    pub fn stocked_savers(&self, fortune: &Fortune, plan: &SavingsPlan, price: u64) -> Savers {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let purse = purses.at(Ref::<Purse>::new(fortune.household));
                #[comptime]
                match &fortune.spread {
                    ComptimeOption::Some(cash) => {
                        plan.orders(&purse, cash, price, fortune.lot).savers
                    }
                    ComptimeOption::None => {
                        plan.orders(&purse, &stored(&purse), price, fortune.lot)
                            .savers
                    }
                }
            }
            ComptimeOption::None => {
                let spare = positive(narrowed(fortune.cash), plan.goal);
                let ready = native(plan.stock) >= native(plan.target) && native(spare) >= price;
                Savers {
                    stocked_bands: u32::cast_from(native(plan.stock) >= native(plan.target)),
                    members: select(ready, fortune.people, 0),
                    spare: select(ready, spare, zero()),
                    units: narrowed(select(
                        ready,
                        quotient(native(spare), max(price, 1u64)),
                        0u64,
                    )),
                }
            }
        }
    }

    pub fn stocked_cash(&self, household: &ActorView, threshold: Ticks) -> Ticks {
        #[comptime]
        match &self.purses {
            ComptimeOption::None => zero(),
            ComptimeOption::Some(purses) => {
                let purse = purses.at(Ref::<Purse>::new(household.id().row()));
                let people = household.living_members().extract(LOW_WORD);
                let cash = stored(&purse);
                let mut spare = 0u64;
                for rank in 1..comptime!(cohorts::BANDS) {
                    let at = At::<crate::tables::Band>::new(rank);
                    let band = cash.band(rank);
                    let held = native(purse.bread(at));
                    let target = cohorts::portion(native(threshold), purse.people(at), people);
                    spare += select(held >= target && target > 0, band.amount, 0u64);
                }
                narrowed(select(people > 1, spare, 0u64))
            }
        }
    }

    pub fn renters(&self, household: &ActorView, rent: u32, lot: u32) -> u32 {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let row = household.id().row();
                let purse = purses.at(Ref::<Purse>::new(row));
                let cash = stored(&purse);
                let mut able = 0u32;
                for rank in 0..comptime!(cohorts::BANDS) {
                    let at = At::<crate::tables::Band>::new(rank);
                    let debt = quotient_up(
                        native(purse.arrears(at)),
                        u64::cast_from(max(purse.people(at), 1)),
                    );
                    able += cash.band(rank).reaching(
                        u64::cast_from(rent) + debt,
                        mix((lot ^ mix(row)) + rank),
                        comptime!(HOUSEHOLD_CASH.shape),
                    );
                }
                able
            }
            ComptimeOption::None => household.living_members().extract(LOW_WORD),
        }
    }

    pub fn eaten(&self, row: u32, rank: u32) -> u32 {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                purses
                    .at(Ref::<Purse>::new(row))
                    .eaten(At::<crate::tables::Band>::new(rank))
            }
            ComptimeOption::None => 0u32.runtime(),
        }
    }

    pub fn forecast(&self, row: u32, rank: u32) -> Ticks {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                purses
                    .at(Ref::<Purse>::new(row))
                    .income(At::<crate::tables::Band>::new(rank))
            }
            ComptimeOption::None => zero(),
        }
    }

    pub fn affected(&self, row: u32, #[comptime] kind: u32) -> u32 {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let purse = purses.at(Ref::<Purse>::new(row));
                let mut total = 0u32;
                for rank in 0..comptime!(cohorts::BANDS) {
                    total += purse.sufferers(At::<crate::tables::Trial>::new(
                        rank * comptime!(TRIALS as u32) + comptime!(kind),
                    ));
                }
                total
            }
            ComptimeOption::None => 0u32.runtime(),
        }
    }

    pub fn shared(&self) -> bool {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(_) => true.runtime(),
            ComptimeOption::None => false.runtime(),
        }
    }

    pub fn look(&self, household: &ActorView) -> Fortune {
        self.glance(household, self.purchase_lot())
    }

    pub fn glance(&self, household: &ActorView, lot: u32) -> Fortune {
        let row = household.id().row();
        let spread = #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                ComptimeOption::new_Some(stored(&purses.at(Ref::<Purse>::new(row))))
            }
            ComptimeOption::None => ComptimeOption::new_None(),
        };
        Fortune {
            spread,
            household: row,
            people: household.living_members().extract(LOW_WORD),
            cash: native(household.cash()),
            lot: lot ^ mix(row),
        }
    }
}

#[derive(CubeType, CubeTypeMut)]
pub struct Savers {
    pub stocked_bands: u32,
    pub members: u32,
    pub spare: Ticks,
    pub units: Ticks,
}

#[cube]
impl Savers {
    fn empty() -> Savers {
        Savers {
            stocked_bands: 0u32,
            members: 0u32,
            spare: zero(),
            units: zero(),
        }
    }

    fn include(&mut self, money: &Layer, goal: u64, unit: u64, lot: u32) -> u64 {
        let able = money
            .part(goal + unit, lot, comptime!(HOUSEHOLD_CASH.shape))
            .richer;
        let available = able.amount - goal * u64::cast_from(able.members);
        let buyers = u64::cast_from(max(able.members, 1));
        let claim = quotient(quotient(available, buyers), unit) * buyers;
        self.members += able.members;
        self.spare = narrowed(native(self.spare) + available);
        self.units = narrowed(native(self.units) + claim);
        claim
    }
}

#[derive(CubeType)]
pub struct Budget {
    pub units: Ticks,
    pub power: Ticks,
}

#[derive(CubeType)]
pub struct FoodBudget {
    pub forecast: Ticks,
    pub days: u32,
    pub price: u32,
    pub least: u32,
    pub most: u32,
}

#[cube]
impl Fortune {
    fn each(&self, amount: u64) -> u64 {
        quotient_up(amount, u64::cast_from(max(self.people, 1)))
    }

    pub fn able_to_pay(&self, each: u64, budget: Ticks) -> u64 {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => {
                let reserved = self.each(self.cash - min(native(budget), self.cash));
                u64::cast_from(spread.reaching(each + reserved, self.lot))
            }
            ComptimeOption::None => quotient(native(budget), max(each, 1u64)),
        }
    }

    pub fn held_below(&self, least: u64, people: u32) -> u64 {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => {
                let poor = self.people - min(spread.reaching(least, self.lot), self.people);
                let wanted = least * u64::cast_from(poor);
                let held = wanted - min(spread.missing(least, self.lot), wanted);
                quotient(
                    held * u64::cast_from(min(people, poor)),
                    u64::cast_from(max(poor, 1)),
                )
            }
            ComptimeOption::None => 0u64.runtime(),
        }
    }

    pub fn people_with(&self, least: u64) -> u32 {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => spread.reaching(least, self.lot),
            ComptimeOption::None => self.people,
        }
    }

    pub fn daily_units(&self, means: &Means, food: &FoodBudget) -> u64 {
        let price = u64::cast_from(max(food.price, 1));
        let days = u64::cast_from(max(food.days, 1));
        let per_person = u64::cast_from(crate::policy::POLICY_SCALE);
        let income = quotient(native(food.forecast), per_person) + quotient(self.cash, days);
        let budget = quotient(income, 5) * 4;
        let shared = min(
            quotient(budget, price),
            u64::cast_from(self.people) * u64::cast_from(food.most),
        );
        let mut units = shared;
        #[comptime]
        if let ComptimeOption::Some(spread) = &self.spread {
            if self.people > 1 {
                units = u64::cast_from(self.people) * u64::cast_from(food.least);
                let mut wages = 0u64;
                for rank in 0..comptime!(cohorts::BANDS) {
                    wages += native(means.forecast(self.household, rank));
                }
                let weights = select(wages > 0, wages, u64::cast_from(self.people));
                let mut forecast = Split::new(food.forecast, narrowed(weights));
                for rank in 0..comptime!(cohorts::BANDS) {
                    let cash = spread.band(rank);
                    if cash.members > 0 {
                        let share = select(
                            wages > 0,
                            means.forecast(self.household, rank),
                            narrowed(u64::cast_from(cash.members)),
                        );
                        let earned = native(forecast.next(share));
                        let wage = quotient(earned, per_person * u64::cast_from(cash.members));
                        for unit in food.least + 1..food.most + 1 {
                            let bill = quotient_up(price * u64::cast_from(unit), 4) * 5;
                            let required = (bill - min(wage, bill)) * days;
                            let buyers = cash.reaching(
                                required,
                                mix(self.lot + rank),
                                comptime!(HOUSEHOLD_CASH.shape),
                            );
                            units += u64::cast_from(buyers);
                        }
                    }
                }
            }
        }
        units
    }

    pub fn is_alone(&self) -> bool {
        self.people == 1
    }

    pub fn taking_turns(&self, members: u32, turn: u32, every: u32) -> u32 {
        let every = max(every, 1);
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(_) => turnout(mix(self.lot + every), members, 1u32, every),
            ComptimeOption::None => select(turn.is_multiple_of(every), members, 0u32),
        }
    }

    pub fn buying_power(&self, power: Ticks, cost: u64, price: u32) -> Ticks {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => {
                let unit = u64::cast_from(max(price, 1));
                let dearer = cost + (cost >> comptime!(PRICE_DRIFT));
                let able = spread.affordable(self.each(dearer), unit, self.lot);
                minimum(power, narrowed(able))
            }
            ComptimeOption::None => power,
        }
    }

    pub fn spendable(&self, unit: u64) -> u64 {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => select(
                self.people <= 1,
                self.cash,
                min(spread.spendable(unit, self.lot), self.cash),
            ),
            ComptimeOption::None => self.cash,
        }
    }

    pub fn saving(&self, savings: Ticks) -> u32 {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => spread.reaching(self.each(native(savings)), self.lot),
            ComptimeOption::None => select(native(savings) <= self.cash, self.people, 0u32),
        }
    }

    pub fn price_savings(&self, stocked_bands: u32, reserve: Ticks, price: u32) -> Savers {
        let mut savers = Savers::empty();
        savers.stocked_bands = stocked_bands;
        #[comptime]
        if let ComptimeOption::Some(cash) = &self.spread {
            let goal = quotient_up(native(reserve), u64::cast_from(max(cash.members(), 1)));
            let unit = u64::cast_from(max(price, 1));
            for rank in 0..cash.bands() {
                let money = cash.band(rank);
                if (stocked_bands & (1u32 << rank)) != 0 && money.amount >= goal + unit {
                    savers.include(&money, goal, unit, mix(self.lot + rank));
                }
            }
        }
        savers
    }

    pub fn replacement_budget(&self, wanted: u32, savers: &Savers, price: u32) -> Budget {
        let people = max(self.people, 1);
        let buyers = picked(
            mix(self.lot + price),
            min(wanted, people),
            min(savers.members, people),
            people,
        );
        let each = quotient(native(savers.spare), u64::cast_from(max(savers.members, 1)));
        Budget {
            units: narrowed(u64::cast_from(buyers)),
            power: narrowed(each * u64::cast_from(buyers)),
        }
    }

    fn whole(&self, price: Ticks) -> u64 {
        select(
            self.people == 1,
            1u64,
            max(u64::cast_from(price.extract(LOW_WORD)), 1u64),
        )
    }

    pub fn missing(&self, needed: Ticks, price: Ticks) -> Ticks {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => narrowed(spread.missing_whole(
                self.each(native(needed)),
                self.whole(price),
                self.lot,
            )),
            ComptimeOption::None => positive(needed, narrowed(self.cash)),
        }
    }

    pub fn receive_help(&mut self, amount: Ticks, price: Ticks) {
        let unit = self.whole(price);
        #[comptime]
        match &mut self.spread {
            ComptimeOption::Some(spread) => spread.raise_poorest(native(amount), unit, self.lot),
            ComptimeOption::None => (),
        }
    }

    pub fn pay(&mut self, amount: Ticks) {
        #[comptime]
        match &mut self.spread {
            ComptimeOption::Some(spread) => spread.spend(native(amount), 1u64, self.lot),
            ComptimeOption::None => (),
        }
    }
}

pub(crate) fn large_households(scenario: &Scenario) -> bool {
    const PEOPLE_PER_GROUP: usize = 256;
    scenario.config().population_size() as usize / scenario.population_rows().max(1)
        >= PEOPLE_PER_GROUP
}

pub fn purse_plot(scenario: &Scenario, rows: usize) -> Plot {
    const DENSE_GROUP_SIZE: usize = 64;
    let mut schema = Purse::schema();
    let population = scenario.config().population_size() as usize;
    if population / scenario.population_rows().max(1) >= DENSE_GROUP_SIZE {
        schema.parts.clear();
        schema.columns = schema
            .columns
            .into_iter()
            .map(|mut column| {
                column.share = None;
                match column.id {
                    purse::amount::ID if !large_households(scenario) => column.narrow(),
                    purse::bread::ID
                    | purse::coal::ID
                    | purse::wood::ID
                    | purse::arrears::ID
                    | purse::suffered::ID => column.narrow(),
                    _ => column,
                }
            })
            .collect();
    }
    Plot::new(TableShape::over(schema, &Extents::default()), rows)
}

pub(crate) fn open(core: &mut CoreWorld, scenario: &Scenario, state: &State, saved: &[u32]) {
    let households = crate::world::household_rows(
        state.actors.len(),
        state.actors.firms(),
        scenario.population_rows(),
    );
    let rows = scenario.purses(households);
    if rows > 0 {
        core.keep(Store::laid(
            &core.device,
            Purse::NAME,
            [purse_plot(scenario, rows)],
        ));
        core.fill::<Purse>(|table, row| {
            let start = row * PURSE_WORDS;
            if let Some(words) = saved.get(start..start + PURSE_WORDS) {
                restore(table, row, words);
            }
        });
    }
}

fn restore(table: &mut PurseMirror, row: usize, words: &[u32]) {
    let (cash, holdings) = words.split_at(CASH_WORDS);
    let (broke, layers) = cash.split_first().expect("a purse has words");
    for (band, held) in holdings.chunks_exact(BAND_WORDS).enumerate() {
        let wide = |at: usize| u64::from(held[at]) | u64::from(held[at + 1]) << 32;
        table.set_people(row, band, held[0]);
        table.set_working(row, band, held[1]);
        table.set_coal(row, band, wide(BAND_WORDS - 6));
        table.set_wood(row, band, wide(BAND_WORDS - 4));
        table.set_warmed(row, band, held[BAND_WORDS - 2]);
        table.set_eaten(row, band, held[BAND_WORDS - 1]);
        table.set_bread(row, band, wide(2));
        table.set_income(row, band, wide(4));
        table.set_arrears(row, band, wide(6));
        for trial in 0..TRIALS {
            let at = band * TRIALS + trial;
            let word = 8 + trial * TRIAL_WORDS;
            table.set_sufferers(row, at, held[word]);
            table.set_suffered(row, at, wide(word + 1));
            table.set_squared(row, at, wide(word + 3));
        }
    }
    table.set_broke(row, *broke);
    layers
        .chunks_exact(Portrait::LAYER_WORDS)
        .enumerate()
        .for_each(|(rank, layer)| {
            table.set_members(row, rank, layer[0]);
            table.set_amount(row, rank, u64::from(layer[1]) | u64::from(layer[2]) << 32);
            table.set_height(row, rank, layer[3]);
        });
}

pub fn history(core: &CoreWorld, version: Version) -> Result<Vec<u32>> {
    match core.tables.get(Purse::NAME) {
        None => Ok(Vec::new()),
        Some(_) => {
            let columns = [
                purse::broke::ID,
                purse::members::ID,
                purse::amount::ID,
                purse::height::ID,
                purse::people::ID,
                purse::working::ID,
                purse::bread::ID,
                purse::income::ID,
                purse::arrears::ID,
                purse::sufferers::ID,
                purse::suffered::ID,
                purse::squared::ID,
                purse::coal::ID,
                purse::wood::ID,
                purse::warmed::ID,
                purse::eaten::ID,
            ];
            let mut read = core.read_columns(version, &columns)?;
            let mirror = Mirror::from(read.table::<Purse>());
            let rows = mirror.rows;
            let table = PurseMirror::from(mirror);
            let mut words = (0..rows)
                .flat_map(|row| {
                    let layers = (0..Rank::ALL as usize).flat_map(|rank| {
                        let amount = table.amount(row, rank);
                        [
                            table.members(row, rank),
                            amount as u32,
                            (amount >> 32) as u32,
                            table.height(row, rank),
                        ]
                    });
                    let holdings = (0..HOUSEHOLD_BANDS).flat_map(|band| {
                        fn halves(v: u64) -> [u32; 2] {
                            [v as u32, (v >> 32) as u32]
                        }
                        let amounts = [
                            table.bread(row, band),
                            table.income(row, band),
                            table.arrears(row, band),
                        ];
                        let trials = (band * TRIALS..(band + 1) * TRIALS).flat_map(|at| {
                            let [days, hi_days] = halves(table.suffered(row, at));
                            let [squares, hi_squares] = halves(table.squared(row, at));
                            [table.sufferers(row, at), days, hi_days, squares, hi_squares]
                        });
                        [table.people(row, band), table.working(row, band)]
                            .into_iter()
                            .chain(amounts.into_iter().flat_map(halves))
                            .chain(trials)
                            .chain(halves(table.coal(row, band)))
                            .chain(halves(table.wood(row, band)))
                            .chain([table.warmed(row, band), table.eaten(row, band)])
                    });
                    std::iter::once(table.broke(row))
                        .chain(layers)
                        .chain(holdings)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            words.resize(core.rows::<Actor>() * PURSE_WORDS, 0);
            Ok(words)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        configuration::Configured,
        tables::{Actors, Crew, CrewRow, Seat},
        world::{Opening, World},
    };
    use bad_econ_compute::{
        storage::words::{equal, ticks, zero},
        testing::device,
    };
    use bad_econ_core::{parameters, table::Unique};
    use bad_econ_domain::{Detail, Economy, Experiment, Field, GroupTarget};

    #[parameters]
    struct Payment {
        amount: u32,
    }

    #[system(over = Actor)]
    fn help_groups(
        mut group: ActorRow,
        profiles: Profiles<Reading>,
        wallets: Wallets,
        payment: Payment,
    ) {
        let inhabited = !equal(group.living_members(), zero());
        if inhabited && profiles.at(Ref::beside(group.id())).kind().is_household() {
            let help = ticks(payment.amount, 0);
            let mut fortune = wallets.open(&group.view());
            fortune.receive_help(help, group.food_price());
            wallets.close(&fortune);
            crate::institutions::Support { amount: help }.grant(&mut group);
        }
    }

    #[system(over = Actor)]
    fn charge_groups(
        mut group: ActorRow,
        profiles: Profiles<Reading>,
        wallets: Wallets,
        payment: Payment,
    ) {
        if profiles.at(Ref::beside(group.id())).kind().is_household() {
            let cash = group.cash();
            let bill = minimum(cash, ticks(payment.amount, 0));
            let mut fortune = wallets.open(&group.view());
            fortune.pay(bill);
            wallets.close(&fortune);
            crate::trade::MarketPayment { amount: bill }.pay(&mut group);
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Holding {
        people: u64,
        cash: u64,
    }

    impl Holding {
        fn of(words: &[u32]) -> Self {
            let layers = || words[1..CASH_WORDS].chunks_exact(Portrait::LAYER_WORDS);
            Self {
                people: u64::from(words[0])
                    + layers().map(|layer| u64::from(layer[0])).sum::<u64>(),
                cash: layers()
                    .map(|layer| u64::from(layer[1]) | u64::from(layer[2]) << 32)
                    .sum(),
            }
        }
    }

    #[system(over = Actor)]
    fn plan_for_dependents(mut group: ActorRow, wallets: Wallets) {
        if group.id().row() < 6 {
            let budget = FamilyBudget {
                food: 10u32,
                price: 10u32,
                days: 10u32,
                rent: zero(),
                bread: group.inventory(crate::stock::each_good(crate::kinds::good_word(
                    bad_econ_domain::Good::Bread,
                ))),
                income: group.income_forecast(),
                arrears: group.rent_arrears(),
            };
            let fortune = wallets.look(&group.view());
            group.set_demand(ticks(wallets.supported(&fortune, &budget), 0));
        }
    }

    #[test]
    fn family_support_depends_on_who_earns_owns_and_has_gone_hungry_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        for row in 0..6 {
            let income = [1, 1, 0, 0, 1, 1][row] * 50 * crate::policy::POLICY_SCALE;
            let bread = [0, 0, 50, 50, 0, 0][row];
            let arrears = [0, 0, 0, 0, 10, 10][row];
            for (field, value) in [
                (Field::LivingMembers, 10),
                (Field::Cash, 500),
                (Field::RentArrears, u64::from(arrears)),
                (Field::IncomeForecast, u64::from(income)),
                (Field::Bread, u64::from(bread)),
            ] {
                state.set(field, row, value);
            }
            let purse = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            purse.fill(0);
            purse[..5].copy_from_slice(&[5, 5, 500, 0, 10 << 16]);
            purse[CASH_WORDS] = 5;
            purse[CASH_WORDS + BAND_WORDS] = 5;
            let at = CASH_WORDS + (row % 2) * BAND_WORDS;
            purse[at + 2] = bread;
            purse[at + 4] = income;
            purse[at + 6] = arrears;
            if row >= 4 {
                purse[CASH_WORDS + 8] = 5;
                purse[CASH_WORDS + 9] = 5_000;
            }
        }
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        };
        let world = World::new(&device, opening)?;
        world.play().run(plan_for_dependents);
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        assert_eq!(
            [0, 1, 2, 3, 4, 5].map(|row| state.get(Field::Demand, row)),
            [10, 5, 10, 5, 5, 0]
        );
        Ok(())
    }

    #[system(over = Actor)]
    fn quote_clothes(mut row: ActorRow, means: Means) {
        if row.id().row() < 2 {
            let plan = SavingsPlan {
                stock: ticks(8, 0),
                target: ticks(8, 0),
                goal: ticks(80, 0),
            };
            let savers = means.stocked_savers(&means.look(&row.view()), &plan, 80);
            row.set_demand(ticks(savers.members, 0));
            row.set_due(savers.spare);
            row.set_shortage(savers.units);
        }
    }

    #[system(over = Actor)]
    fn deliver_clothes(mut row: ActorRow, wallets: Wallets) {
        let id = row.id().row();
        if id < 2 {
            let plan = SavingsPlan {
                stock: ticks(8, 0),
                target: ticks(8, 0),
                goal: ticks(80, 0),
            };
            let units = wallets.savings_units(id, &plan, 80);
            let bought = min(units.extract(LOW_WORD), 1);
            let clothes = crate::kinds::good_word(bad_econ_domain::Good::Clothes);
            wallets.spend_savings(id, &plan, clothes, bought, 80);
            crate::trade::MarketPayment {
                amount: ticks(bought * 80, 0),
            }
            .pay(&mut row);
            row.set_purchased(wallets.savings_units(id, &plan, 80));
        }
    }

    #[test]
    fn clothing_purchases_keep_the_charge_and_reserves_with_the_eligible_savers_on_gpu()
    -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        for row in 0..2 {
            state.set(Field::LivingMembers, row, 4);
            state.set(Field::Cash, row, 250);
            state.set(Field::Bread, row, 8);
            let purse = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            purse.fill(0);
            purse[1..9].copy_from_slice(&[2, 50, 0, 5 << 16, 2, 200, 0, 10 << 16]);
            let poor = CASH_WORDS + BAND_WORDS;
            let rich = poor + BAND_WORDS;
            purse[poor] = 2;
            purse[rich] = 2;
            purse[rich + 1] = 2;
            purse[poor + row * BAND_WORDS + 2] = 8;
        }
        let world = World::new(
            &device,
            Opening {
                config: Configured::new(&device, &scenario, &state),
                capacity: state.actors.len(),
                balances: Vec::new(),
                scenario,
                state: state.clone(),
            },
        )?;
        world.play().run(quote_clothes).run(deliver_clothes);
        settle_wallets(&world, &world.play());
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        let both = |field| [0, 1].map(|row| state.get(field, row));
        assert_eq!(both(Field::Demand), [0, 2]);
        assert_eq!(both(Field::Due), [0, 160]);
        assert_eq!(both(Field::Shortage), [0, 2]);
        assert_eq!(both(Field::Purchased), [0, 1]);
        assert_eq!(both(Field::Cash), [250, 170]);
        let saved = world.read::<Purse>()?;
        assert_eq!([0, 1].map(|i| saved.amount(0, i)), [50, 200]);
        assert_eq!([1, 2].map(|i| saved.bread(0, i)), [8, 0]);
        assert_eq!([0, 1, 2].map(|i| saved.amount(1, i)), [20, 50, 100]);
        assert_eq!([1, 2, 3].map(|i| saved.people(1, i)), [1, 2, 1]);
        assert_eq!([1, 2, 3].map(|i| saved.bread(1, i)), [4, 0, 4]);
        assert_eq!([1, 2, 3].map(|i| saved.working(1, i)), [1, 0, 1]);
        world.play().run(quote_clothes).run(deliver_clothes);
        settle_wallets(&world, &world.play());
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        assert_eq!(state.get(Field::Demand, 1), 1);
        assert_eq!(state.get(Field::Due, 1), 80);
        assert_eq!(state.get(Field::Purchased, 1), 0);
        assert_eq!(state.get(Field::Cash, 1), 90);
        let saved = world.read::<Purse>()?;
        assert_eq!([0, 1, 2].map(|i| saved.amount(1, i)), [20, 20, 50]);
        assert_eq!([1, 2, 3].map(|i| saved.bread(1, i)), [4, 4, 0]);
        assert_eq!([1, 2, 3].map(|i| saved.working(1, i)), [1, 1, 0]);
        Ok(())
    }

    #[system(over = Actor)]
    fn request_necessities(mut row: ActorRow, means: Means) {
        let id = row.id().row();
        let order = Restock {
            target: ticks(10, 0),
            cycle: zero(),
        };
        if id < 3 {
            let requested = means.order(
                id,
                crate::kinds::good_word(bad_econ_domain::Good::Bread),
                &order,
                row.inventory(crate::stock::each_good(crate::kinds::good_word(
                    bad_econ_domain::Good::Bread,
                ))),
                10,
            );
            row.set_due(requested.power);
            let savers = means.stocked_savers(
                &means.look(&row.view()),
                &SavingsPlan {
                    stock: ticks(10, 0),
                    target: ticks(10, 0),
                    goal: ticks(200, 0),
                },
                1,
            );
            row.set_demand(savers.spare);
            let able = means.renters(&row.view(), 100, 0);
            row.set_shortage(requested.units);
            row.set_housing_available(ticks(able, 0));
        }
        if id >= 5 && id < 8 {
            let fuel = select(
                id == 6,
                crate::kinds::good_word(bad_econ_domain::Good::Wood),
                crate::kinds::good_word(bad_econ_domain::Good::Coal),
            );
            let requested = means.order(id, fuel, &order, ticks(10, 0), 10);
            row.set_due(requested.power);
            row.set_demand(requested.units);
        }
    }

    #[system(over = Actor)]
    fn serve_bread(mut row: ActorRow, wallets: Wallets) {
        let meals = Meals {
            desired: 10u64,
            nutrition: 10u64,
            days: 12u32,
        };
        if row.id().row() == 2 || row.id().row() == 4 {
            let order = Restock {
                target: ticks(10, 0),
                cycle: zero(),
            };
            wallets.sell_to_some(
                &row.view(),
                crate::kinds::good_word(bad_econ_domain::Good::Bread),
                &order,
                select(row.id().row() == 4, 2u32, 5u32),
                10,
            );
        }
        if row.id().row() == 3 {
            let eaten = wallets.eat(&row.view(), ticks(5, 0), &meals);
            let hunger = wallets.hunger(3, 10, eaten.extract(LOW_WORD), 100, 0);
            row.set_shortage(ticks(hunger.people, 0));
        }
        if row.id().row() < 2 {
            let eaten = wallets.eat(&row.view(), ticks(10, 0), &meals);
            row.set_consumed(eaten);
        }
    }

    #[system(over = Actor)]
    fn finish_gathering(row: ActorRow, wallets: Wallets) {
        let id = row.id().row();
        if id < 4 {
            let units = select(id == 2, 3u32, 5u32);
            wallets.gather_firewood(&row.view(), ticks(units, 0), 2);
        }
    }

    #[system(over = Actor)]
    fn shop_for_wood(mut row: ActorRow, means: Means) {
        let id = row.id().row();
        if id < 4 {
            let order = Restock {
                target: ticks(12, 0),
                cycle: zero(),
            };
            let fuel = select(id == 2, 10u32, 12u32);
            let wanted = means.order(
                id,
                crate::kinds::good_word(bad_econ_domain::Good::Wood),
                &order,
                ticks(fuel, 0),
                1,
            );
            row.set_demand(wanted.units);
        }
    }

    #[test]
    fn firewood_remainders_complete_reserves_without_spending_another_farms_fuel_on_gpu()
    -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Shortage,
        )?;
        let mut state = scenario.initial()?;
        for row in 0..4 {
            state.set(Field::LivingMembers, row, 2);
            state.set(Field::HeatingNeed, row, 6);
            state.set(Field::Cash, row, 125);
            let purse = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            purse.fill(0);
            purse[..9].copy_from_slice(&[0, 1, 25, 0, 5 << 16, 1, 100, 0, 10 << 16]);
            let poor = CASH_WORDS + BAND_WORDS;
            let rich = poor + BAND_WORDS;
            purse[poor] = 1;
            purse[rich] = 1;
            purse[poor + BAND_WORDS - 6] = [0, 2, 0, 0][row];
            purse[poor + BAND_WORDS - 4] = [3, 0, 3, 1][row];
            purse[rich + BAND_WORDS - 4] = [4, 3, 4, 6][row];
        }
        let world = World::new(
            &device,
            Opening {
                config: Configured::new(&device, &scenario, &state),
                capacity: state.actors.len(),
                balances: Vec::new(),
                scenario,
                state: state.clone(),
            },
        )?;
        world.play().run(finish_gathering).run(shop_for_wood);
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        let saved = world.read::<Purse>()?;
        assert_eq!([0, 1, 2, 3].map(|row| saved.wood(row, 1)), [6, 2, 3, 1]);
        assert_eq!([0, 1, 2, 3].map(|row| saved.wood(row, 2)), [6, 6, 4, 6]);
        assert_eq!(
            [0, 1, 2, 3].map(|row| state.get(Field::Demand, row)),
            [0, 0, 2, 3]
        );
        Ok(())
    }

    #[system(over = Actor)]
    fn heat_homes(mut row: ActorRow, wallets: Wallets) {
        let id = row.id().row();
        if id == 5 || id == 6 {
            let fuel = select(
                id == 6,
                crate::kinds::good_word(bad_econ_domain::Good::Wood),
                crate::kinds::good_word(bad_econ_domain::Good::Coal),
            );
            let order = Restock {
                target: ticks(10, 0),
                cycle: zero(),
            };
            wallets.sell_to_some(
                &row.view(),
                fuel,
                &order,
                min(row.demand().extract(LOW_WORD), select(id == 5, 3u32, 5u32)),
                10,
            );
        }
        if id < 2 {
            let plan = Heating {
                comfort: 10u64,
                minimum: 10u64,
                days: 0u32,
            };
            let fire = wallets.heat(id, ticks(5, 0), ticks(5, 0), &plan);
            let cold = wallets.cold(id, 10, u32::cast_from(fire.served), 100, 0);
            row.set_heating_served(narrowed(fire.served));
            row.set_cohort_cold_exposure(ticks(cold.mean(10), 0));
        }
    }

    #[test]
    fn stocks_and_arrears_belong_to_the_households_that_hold_them_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        for row in 0..8 {
            for (field, value) in [
                (Field::LivingMembers, 10),
                (Field::Cash, 500),
                (Field::RentArrears, 50),
                (Field::Bread, 10),
            ] {
                state.set(field, row, value);
            }
            let purse = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            purse.fill(0);
            purse[..5].copy_from_slice(&[5, 5, 500, 0, 10 << 16]);
            let poor = CASH_WORDS;
            let rich = poor + BAND_WORDS;
            purse[poor] = 5;
            purse[rich] = 5;
            purse[poor + 2] = [0, 5, 10, 0, 10, 0, 0, 0][row];
            purse[rich + 2] = [10, 5, 0, 5, 0, 10, 10, 10][row];
            purse[poor + (row % 2) * BAND_WORDS + 6] = 50;
            match row {
                5 | 6 => purse[poor + BAND_WORDS - 4] = 10,
                7 => purse[rich + BAND_WORDS - 4] = 10,
                _ => {
                    purse[rich + BAND_WORDS - 6] = 5;
                    purse[poor + (row % 2) * BAND_WORDS + BAND_WORDS - 4] = 5;
                }
            }
        }
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        };
        let world = World::new(&device, opening)?;
        world
            .play()
            .run(request_necessities)
            .run(serve_bread)
            .run(heat_homes);
        state.values = world.ledger(Version::Live)?;
        let both = |field| [0, 1].map(|row| state.get(field, row));
        assert_eq!(both(Field::Shortage), [5, 0]);
        assert_eq!(
            [0, 1, 2].map(|row| state.get(Field::Demand, row)),
            [400, 400, 0]
        );
        assert_eq!(both(Field::HeatingServed), [10, 5]);
        assert_eq!(both(Field::CohortColdExposure), [0, 500]);
        assert_eq!(both(Field::Consumed), [5, 10]);
        assert_eq!(both(Field::HousingAvailable), [5, 0]);
        assert_eq!([0, 1, 2].map(|row| state.get(Field::Due, row)), [0, 0, 56]);
        assert_eq!(state.get(Field::Shortage, 2), 5);
        let table = world.read::<Purse>()?;
        assert_eq!([0, 1].map(|row| table.coal(row, 1)), [0, 5]);
        assert_eq!([0, 1].map(|rank| table.warmed(1, rank)), [0, 5]);
        assert_eq!(
            [1, TRIALS + 1].map(|trial| table.sufferers(1, trial)),
            [5, 0]
        );
        assert_eq!(table.bread(2, 0), 10);
        assert_eq!(table.bread(2, 1), 5);
        assert_eq!(table.amount(2, 0), 450);
        assert_eq!(state.get(Field::Shortage, 3), 5);
        assert_eq!([0, 1].map(|band| table.bread(3, band)), [0, 0]);
        assert_eq!([0, 1].map(|band| table.eaten(3, band)), [0, 5]);
        assert_eq!([0, TRIALS].map(|trial| table.sufferers(3, trial)), [5, 0]);
        assert_eq!([0, 1, 2].map(|i| table.people(4, i)), [5, 2, 3]);
        assert_eq!([0, 1, 2].map(|i| table.bread(4, i)), [10, 2, 0]);
        assert_eq!([0, 1].map(|i| table.amount(4, i)), [180, 300]);
        assert_eq!(
            [5, 6, 7].map(|row| state.get(Field::Demand, row)),
            [5, 5, 5]
        );
        assert_eq!([5, 6, 7].map(|row| state.get(Field::Due, row)), [56, 56, 0]);
        assert_eq!([5, 6, 7].map(|row| table.wood(row, 0)), [10, 10, 0]);
        assert_eq!([5, 6, 7].map(|row| table.wood(row, 1)), [0, 5, 10]);
        assert_eq!([0, 1, 2].map(|rank| table.coal(5, rank)), [0, 3, 0]);
        assert_eq!([0, 1].map(|rank| table.amount(5, rank)), [270, 200]);
        assert_eq!(table.amount(6, 0), 450);
        Ok(())
    }

    #[system(over = Actor)]
    fn quote_bread(mut row: ActorRow, means: Means) {
        let id = row.id().row();
        if id < 3 {
            let order = Restock {
                target: ticks(10, 0),
                cycle: zero(),
            };
            let bread = crate::kinds::good_word(bad_econ_domain::Good::Bread);
            let held = row.inventory(crate::stock::each_good(bread));
            let requested = means.order(id, bread, &order, held, 10);
            row.set_shortage(means.bread_needed(id, order.target, held));
            row.set_demand(requested.units);
            row.set_due(requested.power);
        }
    }

    #[system(over = Actor)]
    fn buy_quoted_bread(mut row: ActorRow, wallets: Wallets) {
        let id = row.id().row();
        if id < 3 {
            let order = Restock {
                target: ticks(10, 0),
                cycle: zero(),
            };
            let bread = crate::kinds::good_word(bad_econ_domain::Good::Bread);
            let offered = select(id == 2, 2u32, 5u32);
            let bought = min(row.demand().extract(LOW_WORD), offered);
            crate::trade::Purchase {
                good: crate::stock::each_good(bread),
                units: ticks(bought, 0),
            }
            .collect(&mut row);
            wallets.sell_to_some(&row.view(), bread, &order, bought, 10);
            crate::trade::MarketPayment {
                amount: ticks(bought * 10, 0),
            }
            .pay(&mut row);
        }
    }

    #[system(over = Actor)]
    fn eat_after_checkout(mut row: ActorRow, wallets: Wallets) {
        let id = row.id().row();
        if id < 3 {
            let meals = Meals {
                desired: 10u64,
                nutrition: 10u64,
                days: 1u32,
            };
            let bread =
                crate::stock::each_good(crate::kinds::good_word(bad_econ_domain::Good::Bread));
            let eaten = wallets.eat(&row.view(), row.inventory(bread), &meals);
            let hunger = wallets.hunger(id, 10, eaten.extract(LOW_WORD), 100, 0);
            row.set_consumed(eaten);
            row.set_shortage(ticks(hunger.people, 0));
        }
    }

    #[test]
    fn bread_orders_charges_and_meals_follow_the_buyers_reserves_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        for (row, poor_stock) in [4, 0, 2].into_iter().enumerate() {
            state.set(Field::LivingMembers, row, 10);
            state.set(Field::Cash, row, 545);
            state.set(Field::Bread, row, 4);
            let wallet = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            wallet.fill(0);
            wallet[1..9].copy_from_slice(&[5, 45, 0, 3 << 16, 5, 500, 0, 10 << 16]);
            let poor = CASH_WORDS + BAND_WORDS;
            let rich = poor + BAND_WORDS;
            wallet[poor] = 5;
            wallet[rich] = 5;
            wallet[poor + 2] = poor_stock;
            wallet[rich + 2] = 4 - poor_stock;
        }
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        };
        let world = World::new(&device, opening)?;
        world.play().run(quote_bread).run(buy_quoted_bread);
        settle_wallets(&world, &world.play());
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        let orders = |field| [0, 1, 2].map(|row| state.get(field, row));
        assert_eq!(orders(Field::Shortage), [6, 6, 6]);
        assert_eq!(orders(Field::Due), [56, 11, 33]);
        assert_eq!(orders(Field::Demand), [5, 1, 3]);
        assert_eq!(orders(Field::Cash), [495, 535, 525]);
        assert_eq!(orders(Field::Bread), [9, 5, 6]);
        let table = world.read::<Purse>()?;
        let savings = |row| [0, 1, 2].map(|rank| table.amount(row, rank));
        let bread = |row| [1, 2, 3].map(|rank| table.bread(row, rank));
        assert_eq!(savings(0), [45, 450, 0]);
        assert_eq!(savings(1), [45, 90, 400]);
        assert_eq!(savings(2), [45, 180, 300]);
        assert_eq!(bread(0), [4, 5, 0]);
        assert_eq!(bread(1), [0, 1, 4]);
        assert_eq!(bread(2), [2, 2, 2]);
        world.play().run(eat_after_checkout);
        world.check()?;
        state.values = world.ledger(Version::Live)?;
        let meals = |field| [0, 1, 2].map(|row| state.get(field, row));
        assert_eq!(meals(Field::Consumed), [9, 5, 6]);
        assert_eq!(meals(Field::Shortage), [1, 5, 4]);
        Ok(())
    }

    #[system(over = Crew)]
    fn deposit_pay(mut crew: CrewRow, actors: Actors, wallets: Wallets) {
        let row = crew.id().row();
        if row < 2 {
            crew.set_hired(At::<Seat>::new(0), 2);
            crew.set_pay(At::<Seat>::new(0), ticks(300, 0));
            crew.set_hired(At::<Seat>::new(1), 3);
            crew.set_pay(At::<Seat>::new(1), ticks(600, 0));
            let household = actors.claim(Unique::<Actor>::beside::<Crew>(crew.own()));
            let received = ticks(900, 0);
            wallets.wages(&household.view(), &crew.view(), received);
            crate::posting::Wages { gross: received }.receive(&mut household.employee());
        }
    }

    #[test]
    fn crew_wages_follow_the_workers_across_savings_bands_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let mut state = scenario.initial()?;
        for row in 0..2 {
            for (field, value) in [
                (Field::LivingMembers, 10),
                (Field::Cash, 500),
                (Field::IncomeForecast, 0),
                (Field::RentArrears, 50),
                (Field::Bread, 10),
            ] {
                state.set(field, row, value);
            }
            let purse = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
            purse.fill(0);
            purse[..5].copy_from_slice(&[5, 5, 500, 0, 10 << 16]);
            purse[CASH_WORDS] = 5;
            purse[CASH_WORDS + BAND_WORDS] = 5;
            purse[CASH_WORDS + row * BAND_WORDS + 1] = 5;
            purse[CASH_WORDS + 2] = 10;
            purse[CASH_WORDS + 6] = 50;
        }
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state,
        };
        let world = World::new(&device, opening)?;
        world.play().run(deposit_pay);
        let table = world.read::<Purse>()?;
        for row in 0..2 {
            let amounts = |rank| table.amount(row, rank);
            let total = |read: &dyn Fn(usize) -> u64| (0..HOUSEHOLD_BANDS).map(read).sum::<u64>();
            assert_eq!((0..HOUSEHOLD_BANDS - 1).map(amounts).sum::<u64>(), 1_400);
            assert_eq!(total(&|i| u64::from(table.people(row, i))), 10);
            assert_eq!(total(&|i| u64::from(table.working(row, i))), 5);
            assert_eq!(total(&|i| table.bread(row, i)), 10);
            assert_eq!(total(&|i| table.arrears(row, i)), 50);
        }
        assert_eq!([0, 1, 2].map(|i| table.amount(0, i)), [500, 300, 600]);
        assert_eq!([0, 1].map(|i| table.amount(1, i)), [500, 900]);
        assert_eq!([1, 2, 3].map(|i| table.income(0, i)), [0, 9_900, 19_800]);
        assert_eq!([0, 1, 2].map(|i| table.income(1, i)), [0, 9_900, 19_800]);
        assert_eq!([0, 1].map(|i| table.broke(i)), [0, 5]);
        assert_eq!(table.working(0, 1), 0);
        assert_eq!(table.bread(0, 2), 4);
        assert_eq!(table.arrears(0, 3), 30);
        assert_eq!(table.bread(1, 0), 10);
        assert_eq!(table.arrears(1, 0), 50);
        Ok(())
    }

    #[test]
    fn wallets_keep_everybody_and_all_their_cash_however_often_they_pay_on_gpu() -> Result<()> {
        let device = device(64)?;
        let scenario = Scenario::for_people(
            2_000,
            Detail::from(GroupTarget::at_least_one(50)),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let state = scenario.initial()?;
        let groups = scenario.population_rows();
        let living = (0..groups)
            .map(|row| state.get(Field::LivingMembers, row))
            .collect::<Vec<_>>();
        let opening = Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state,
        };
        let world = World::new(&device, opening)?;
        settle_wallets(&world, &world.play());
        for amount in [0, 1, 700, 5_000] {
            for visit in 0..2 {
                world.play().tune(Payment { amount }).run(help_groups);
                world.play().tune(Payment { amount }).run(charge_groups);
                let ledger = world.ledger(Version::Live)?;
                let held = history(&world, Version::Live)?
                    .chunks_exact(PURSE_WORDS)
                    .take(groups)
                    .map(Holding::of)
                    .collect::<Vec<_>>();
                let owned = living
                    .iter()
                    .zip(ledger.read(0..groups).iter())
                    .map(|(&people, &cash)| Holding { people, cash })
                    .collect::<Vec<_>>();
                assert_eq!(held, owned, "{amount} on visit {visit}");
            }
        }
        Ok(())
    }
}
