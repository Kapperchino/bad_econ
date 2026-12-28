use crate::{
    hardship::{Ordeal, Strain},
    kinds::{Kind, KindExpand},
    tables::{
        Actor, ActorRow, ActorView, Profiles, Purse, PurseMirror, PurseRow, PurseView, Purses,
        Rank, purse,
    },
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::random::mix,
    storage::{
        codes::Code,
        layout::LOW_WORD,
        words::{Ticks, minimum, narrowed, native, positive, quotient, quotient_up, ratio},
    },
};
use bad_econ_core::{
    bundle,
    groups::{Layer, Portrait, Shape, Spread, picked, turnout},
    play::Play,
    system,
    system::{Draw, Purpose},
    table::{At, ColumnMarker, Mirror, Reading, Reads, Ref, TableName, Unique},
    world::{TableStore, Version, World as CoreWorld},
};
use bad_econ_domain::{CASH_WORDS, PURSE_WORDS, Scenario, TRIAL_WORDS, TRIALS, codes::word_codes};
use cubecl::prelude::*;

pub const HOUSEHOLD_CASH: Portrait = Portrait {
    shape: Shape::ManyPoor,
    layers: Rank::ALL,
};

const _: () = assert!(HOUSEHOLD_CASH.words() == CASH_WORDS);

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
        let layer = spread.layer(rank);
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
        purses.claim(Unique::<Purse>::assume(Ref::<Purse>::new(household)))
    }

    pub fn open(&self, household: &ActorView) -> Fortune {
        let row = household.id().row();
        let people = household.living_members().extract(LOW_WORD);
        let cash = native(household.cash());
        let lot = self.draw.word(0) ^ mix(row);
        let unit = u64::cast_from(max(household.food_price().extract(LOW_WORD), 1));
        let spread = #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut spread = stored(&Self::claim(purses, row).view());
                let worked = min(household.employed().extract(LOW_WORD), people);
                let earners = select(worked > 0, worked, people);
                spread.settle_earned(people, earners, cash, unit, lot);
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

    pub fn endure(&self, household: u32, trial: u32, strain: &Strain, living: u32) -> Ordeal {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household);
                let ordeal = Ordeal::at(&purse.view(), trial).endured(strain, living);
                ordeal.settle(&mut purse, trial);
                ordeal
            }
            ComptimeOption::None => Ordeal::none(),
        }
    }

    pub fn mourn(&self, household: u32, trial: u32, dead: u32, others: u32, living: u32) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut purse = Self::claim(purses, household);
                let ordeal = Ordeal::at(&purse.view(), trial);
                let lost = ordeal.part(others, living);
                ordeal.without(&lost).bury(dead).settle(&mut purse, trial);
            }
            ComptimeOption::None => (),
        }
    }

    pub fn share_hardship(&self, giver: u32, host: u32, movers: u32, living: u32) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let mut leaving = Self::claim(purses, giver);
                let mut joining = Self::claim(purses, host);
                for trial in 0..comptime!(TRIALS as u32) {
                    let held = Ordeal::at(&leaving.view(), trial);
                    let moving = held.part(movers, living);
                    Ordeal::at(&joining.view(), trial)
                        .joined(&moving)
                        .settle(&mut joining, trial);
                    held.without(&moving).settle(&mut leaving, trial);
                }
            }
            ComptimeOption::None => (),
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
                        store(&mut Self::claim(purses, fortune.household), spread);
                    }
                    ComptimeOption::None => (),
                }
            }
            ComptimeOption::None => (),
        }
    }

    pub fn sell_to_some(&self, household: &ActorView, units: u32, price: u64, least: u64) {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(purses) => {
                let row = household.id().row();
                let people = household.living_members().extract(LOW_WORD);
                let apart = units < people || least > price;
                if row < purses.count() && people > 0 && apart {
                    let mut purse = Self::claim(purses, row);
                    let mut spread = stored(&purse.view());
                    let lot = mix(self.draw.word(3) ^ mix(row) ^ u32::cast_from(price));
                    spread.sell(units, price, least, lot);
                    store(&mut purse, &spread);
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

#[system(over = Actor)]
fn settle_wallet(actor: ActorRow, profiles: Profiles<Reading>, wallets: Wallets) {
    if profiles.at(Ref::beside(actor.id())).kind().is_household() {
        wallets.record(&actor.view());
    }
}

pub fn settle_wallets(world: &CoreWorld, day: &Play<'_>) {
    world.tables.get(Purse::NAME).into_iter().for_each(|_| {
        day.run(settle_wallet);
    });
}

#[cube]
impl Means {
    pub fn shared(&self) -> bool {
        #[comptime]
        match &self.purses {
            ComptimeOption::Some(_) => true.runtime(),
            ComptimeOption::None => false.runtime(),
        }
    }

    pub fn look(&self, household: &ActorView) -> Fortune {
        self.glance(household, self.draw.word(2))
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

#[derive(CubeType)]
pub struct Savers {
    pub members: u32,
    pub spare: Ticks,
}

#[cube]
impl Savers {
    pub fn only(&self, members: u32) -> Savers {
        let kept = min(members, self.members);
        Savers {
            members: kept,
            spare: ratio(self.spare, kept, max(self.members, 1)).value,
        }
    }

    pub fn whole_units(&self, price: u32) -> Ticks {
        let half = u64::cast_from(self.members / 2);
        let money = quotient(native(self.spare), u64::cast_from(max(price, 1)));
        narrowed(max(u64::cast_from(self.members), money - min(money, half)))
    }
}

#[derive(CubeType)]
pub struct Budget {
    pub units: Ticks,
    pub power: Ticks,
}

#[cube]
impl Fortune {
    fn of(
        spread: ComptimeOption<Spread>,
        household: u32,
        people: u32,
        cash: u64,
        lot: u32,
    ) -> Fortune {
        Fortune {
            spread,
            household,
            people,
            cash,
            lot,
        }
    }

    pub fn share_leaving(&mut self, people: u32, leavers: Code<Leavers>, share: Ticks) -> Fortune {
        let mut amount = native(share);
        let spread = #[comptime]
        match &mut self.spread {
            ComptimeOption::Some(spread) => {
                let mut leaving = Spread::empty(comptime!(HOUSEHOLD_CASH));
                if leavers.is(Leavers::Poorest) {
                    leaving.join(&spread.depart_poorest(people));
                } else {
                    leaving.join(&spread.depart(people, self.lot));
                }
                amount = leaving.amount();
                ComptimeOption::new_Some(leaving)
            }
            ComptimeOption::None => ComptimeOption::new_None(),
        };
        self.people -= people;
        self.cash -= amount;
        Fortune::of(spread, self.household, people, amount, self.lot)
    }

    pub fn cash(&self) -> Ticks {
        narrowed(self.cash)
    }

    pub fn welcome(&mut self, others: &Fortune) {
        self.people += others.people;
        self.cash += others.cash;
        #[comptime]
        match &mut self.spread {
            ComptimeOption::Some(spread) =>
            {
                #[comptime]
                match &others.spread {
                    ComptimeOption::Some(others) => spread.join(others),
                    ComptimeOption::None => (),
                }
            }
            ComptimeOption::None => (),
        }
    }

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

    pub fn daily_units(&self, budget: u64, price: u32, least: u32, most: u32) -> u64 {
        let price = u64::cast_from(max(price, 1));
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => {
                let mut units = u64::cast_from(self.people) * u64::cast_from(least);
                for unit in least + 1..most + 1 {
                    let cost = price * u64::cast_from(unit);
                    let wealth = quotient_up(cost * spread.amount(), max(budget, 1u64));
                    units += u64::cast_from(spread.reaching(max(wealth, 1u64), self.lot));
                }
                units
            }
            ComptimeOption::None => min(
                quotient(budget, price),
                u64::cast_from(self.people) * u64::cast_from(most),
            ),
        }
    }

    pub fn sharing(&self) -> u32 {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(_) => max(self.people, 1),
            ComptimeOption::None => 1u32.runtime(),
        }
    }

    pub fn is_alone(&self) -> bool {
        self.people == 1
    }

    pub fn by_chance(&self, people: u32, odds: u32, of: u32) -> u32 {
        turnout(mix(self.lot + of), people, odds, of)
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

    pub fn savers(&self, goal: Ticks, price: u32) -> Savers {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => {
                let goal = self.each(native(goal));
                let able = spread.reach(goal + u64::cast_from(max(price, 1)), self.lot);
                let kept = goal * u64::cast_from(able.members);
                Savers {
                    members: able.members,
                    spare: narrowed(able.amount - min(able.amount, kept)),
                }
            }
            ComptimeOption::None => Savers {
                members: self.people,
                spare: positive(narrowed(self.cash), goal),
            },
        }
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

    pub fn spare(&self, reserve: Ticks) -> Ticks {
        #[comptime]
        match &self.spread {
            ComptimeOption::Some(spread) => {
                narrowed(spread.above(self.each(native(reserve)), self.lot))
            }
            ComptimeOption::None => positive(narrowed(self.cash), reserve),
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

pub(crate) fn opening(
    device: &Device,
    scenario: &Scenario,
    actors: usize,
    saved: &[u32],
) -> Option<TableStore> {
    let written = |rows| {
        TableStore::written::<Purse, PurseMirror>(device, rows, |table| {
            saved
                .chunks_exact(PURSE_WORDS)
                .enumerate()
                .for_each(|(row, words)| {
                    let (cash, trials) = words.split_at(CASH_WORDS);
                    let (broke, layers) = cash.split_first().expect("a purse has words");
                    trials
                        .chunks_exact(TRIAL_WORDS)
                        .enumerate()
                        .for_each(|(trial, words)| {
                            let wide =
                                |at: usize| u64::from(words[at]) | u64::from(words[at + 1]) << 32;
                            table.set_sufferers(row, trial, words[0]);
                            table.set_suffered(row, trial, wide(1));
                            table.set_squared(row, trial, wide(3));
                        });
                    table.set_broke(row, *broke);
                    layers
                        .chunks_exact(Portrait::LAYER_WORDS)
                        .enumerate()
                        .for_each(|(rank, layer)| {
                            table.set_members(row, rank, layer[0]);
                            table.set_amount(
                                row,
                                rank,
                                u64::from(layer[1]) | u64::from(layer[2]) << 32,
                            );
                            table.set_height(row, rank, layer[3]);
                        });
                });
        })
    };
    match scenario.purses(actors) {
        0 => None,
        rows => Some(written(rows)),
    }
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
                purse::sufferers::ID,
                purse::suffered::ID,
                purse::squared::ID,
            ];
            let mut read = core.read_columns(version, &columns)?;
            let mirror = Mirror::from(read.table::<Purse>());
            let rows = mirror.rows;
            let table = PurseMirror::from(mirror);
            Ok((0..rows)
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
                    let trials = (0..TRIALS).flat_map(|trial| {
                        let [days, squares] =
                            [table.suffered(row, trial), table.squared(row, trial)];
                        [
                            table.sufferers(row, trial),
                            days as u32,
                            (days >> 32) as u32,
                            squares as u32,
                            (squares >> 32) as u32,
                        ]
                    });
                    std::iter::once(table.broke(row))
                        .chain(layers)
                        .chain(trials)
                        .collect::<Vec<_>>()
                })
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        configuration::Configured,
        world::{Opening, World},
    };
    use bad_econ_compute::{
        storage::words::{equal, minus, ticks, zero},
        testing::device,
    };
    use bad_econ_core::parameters;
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
            group.add_cash(help);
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
            group.set_cash(minus(cash, bill));
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Holding {
        people: u64,
        cash: u64,
    }

    impl Holding {
        fn of(words: &[u32]) -> Self {
            let layers = || words[1..].chunks_exact(Portrait::LAYER_WORDS);
            Self {
                people: u64::from(words[0])
                    + layers().map(|layer| u64::from(layer[0])).sum::<u64>(),
                cash: layers()
                    .map(|layer| u64::from(layer[1]) | u64::from(layer[2]) << 32)
                    .sum(),
            }
        }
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
