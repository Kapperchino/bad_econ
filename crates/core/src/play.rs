use crate::{
    list::{List, Packed},
    operator::{line_up, pack},
    parameters::Parameters,
    schedule::{StageLaunch, StageTiling},
    settlement::{Credit, Debit, Route},
    stream::{FieldMarker, FieldSpan, StreamStore},
    system::{ConfigId, Echoing, Extent, Lanes, Sharing, StreamBindings, System, SystemSpec, Walk},
    table::{Column, LinksTo, TableName},
    tally::{Cue, Passing, Pooled, Sheet, Tally, Totals},
    world::{Offer, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::group::key_bits,
    system::{
        Cast, Chain, Footing, FrameArg, Instance, InstanceArgument, KeyCount, StandIn, Standings,
    },
};
use burn_wgpu::CubeTensor;
use std::{
    any::TypeId,
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
};

type Source<'a> = Box<dyn Fn() -> InstanceArgument + 'a>;

pub struct Play<'a> {
    world: &'a World,
    totals: Totals,
    issued: RefCell<BTreeSet<TypeId>>,
    sources: RefCell<BTreeMap<ConfigId, Source<'a>>>,
    stand_ins: RefCell<BTreeMap<ConfigId, StandIn>>,
}

impl<'a> Play<'a> {
    pub fn new(world: &'a World) -> Self {
        Self {
            world,
            totals: Totals::default(),
            issued: RefCell::default(),
            sources: RefCell::default(),
            stand_ins: RefCell::default(),
        }
    }

    pub(crate) fn issued<E: crate::settlement::Exchange>(&self) -> bool {
        self.issued.borrow().contains(&TypeId::of::<E>())
    }

    pub(crate) fn mark_issued<E: crate::settlement::Exchange>(&self) {
        self.issued.borrow_mut().insert(TypeId::of::<E>());
    }

    pub(crate) fn world(&self) -> &'a World {
        self.world
    }

    pub fn together<'p>(plays: impl IntoIterator<Item = &'p Self>) -> Plays<'p, 'a> {
        Plays {
            plays: plays.into_iter().collect(),
        }
    }

    pub fn supply<P: FrameArg>(self, source: impl Fn() -> P::RuntimeArg + 'a) -> Self
    where
        P::RuntimeArg: 'static,
    {
        self.lend::<P>(source);
        self
    }

    pub fn lend<P: FrameArg>(&self, source: impl Fn() -> P::RuntimeArg + 'a) -> &Self
    where
        P::RuntimeArg: 'static,
    {
        self.sources.borrow_mut().insert(
            ConfigId::of::<P>(),
            Box::new(move || InstanceArgument::config::<P>(source())),
        );
        self.stand_ins.borrow_mut().remove(&ConfigId::of::<P>());
        self
    }

    pub fn tune<P: Parameters + 'a>(self, parameters: P) -> Self {
        self.supply::<P>(move || parameters.launch())
    }

    fn lends(&self, source: ConfigId) -> bool {
        self.sources.borrow().contains_key(&source)
    }

    fn offer(&self, source: ConfigId) -> Offer {
        let sources = self.sources.borrow();
        sources.get(&source).map_or(Offer::Elsewhere, |lent| {
            Offer::Given(self.stand_in(source, lent))
        })
    }

    fn stand_in(&self, source: ConfigId, lent: &Source<'a>) -> StandIn {
        let held = self.stand_ins.borrow().get(&source).cloned();
        held.unwrap_or_else(|| {
            let stand_in = lent().argument.stand_in();
            self.stand_ins.borrow_mut().insert(source, stand_in.clone());
            stand_in
        })
    }

    fn standings<S: System>(&self, system: &S) -> Standings {
        self.world.standings(system, &|source| self.offer(source))
    }

    fn lends_like(&self, other: &Self, spec: &SystemSpec) -> bool {
        spec.sources()
            .all(|source| self.lends(source) == other.lends(source))
    }

    fn sourced(&self, spec: &SystemSpec) -> Vec<InstanceArgument> {
        let sources = self.sources.borrow();
        spec.sources()
            .filter_map(|config| sources.get(&config))
            .map(|source| source())
            .collect()
    }

    pub fn settle<R: Route>(
        &self,
        debit: Debit<R, impl System>,
        credit: Credit<R, impl System>,
    ) -> &Self {
        self.run(debit.system).run(credit.system)
    }

    pub fn run<S: System>(&self, system: S) -> &Self {
        let instance = self
            .world
            .instance_offered(system, StreamBindings::default(), &|source| {
                self.offer(source)
            });
        let configs = self
            .sourced(&instance.spec)
            .into_iter()
            .map(|argument| argument.argument)
            .collect();
        self.world.launch_stage(StageLaunch {
            systems: &[instance],
            configs,
            tiling: StageTiling::Extent,
            totals: &self.totals,
        });
        self
    }

    pub fn list_many<L: List>(&self, system: impl System) -> Result<StreamStore> {
        self.totals.make_room::<L>(0);
        self.run(system.clone());
        match self.totals.added::<L>(&self.world.device)? {
            0 => (),
            rows => {
                self.totals.make_room::<L>(rows);
                self.run(system);
            }
        }
        Ok(self.list::<L>())
    }

    pub fn list<L: List>(&self) -> StreamStore {
        self.totals.list::<L>()
    }

    pub fn sheet<S: Sheet>(&self) -> CubeTensor {
        self.totals.sheet::<S>()
    }

    pub fn pack<L: List>(&self) -> &Self {
        Self::together([self]).pack::<L>();
        self
    }

    pub fn line_up<L, By>(&self) -> &Self
    where
        L: List,
        By: FieldMarker<Record = L::Row, Value: LinksTo<Target: TableName>>,
    {
        let world = self.world;
        let keys = world.table(<By::Value as LinksTo>::Target::NAME).rows;
        let lined = line_up::<L::Row>(
            &world.device,
            &self.list::<L>(),
            FieldSpan::of::<By>(),
            key_bits(keys + By::Value::LINK_BIAS as usize),
        );
        self.hand_over::<Packed<L>>(lined)
    }

    pub fn hand_over<L: List>(&self, rows: StreamStore) -> &Self {
        self.totals.hand_over::<L>(rows);
        self
    }

    pub fn post_nothing<T: Tally>(&self) -> &Self {
        self.totals
            .clear::<T>(&self.world.device, self.world.table(T::By::NAME).rows);
        self
    }

    pub fn hand_over_sums<S: Tally>(&self, sums: &Pooled<S>) -> &Self {
        self.totals.hand_over_sums(sums);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Billing {
    AtOnce,
    InTurn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ownership {
    Play,
    World,
}

impl Billing {
    fn of(spec: &SystemSpec, lent: impl Fn(ConfigId) -> Ownership) -> Self {
        let walked = match (spec.extent, spec.lanes) {
            (
                Extent::Rows {
                    keys: KeyCount::Fixed(1),
                    ..
                }
                | Extent::Listed { .. },
                Lanes::Single | Lanes::Search | Lanes::Plane,
            ) => spec.filter.is_none() && spec.walk() == Walk::InOrder,
            _ => false,
        };
        let plain = spec.gifts.is_empty() && spec.echoing() == Echoing::Silent;
        let alone = spec
            .resources
            .iter()
            .filter(|touch| touch.sharing == Sharing::Write)
            .all(|touch| touch.source.map(&lent) == Some(Ownership::Play));
        match walked && plain && alone {
            true => Self::AtOnce,
            false => Self::InTurn,
        }
    }
}

struct Scene<'p, 'a> {
    opening: &'p Play<'a>,
    standings: Standings,
    cast: Cast,
    instances: Vec<Instance>,
}

pub struct Plays<'p, 'a> {
    plays: Vec<&'p Play<'a>>,
}

impl<'p, 'a> Plays<'p, 'a> {
    fn standings<S: System>(&self, system: &S) -> Vec<Standings> {
        self.plays
            .iter()
            .map(|play| play.standings(system))
            .collect()
    }

    pub fn run<S: System>(&self, system: S) -> &Self {
        let standings = self.standings(&system);
        let footing = standings
            .iter()
            .map(|standings| Footing::of(&SystemSpec::under(&system, standings)))
            .find(|footing| *footing == Footing::World)
            .unwrap_or(Footing::OwnBuffers);
        match footing {
            Footing::OwnBuffers => self.run_apart_under(system, standings),
            Footing::World => self.run_in_turn(system),
        }
    }

    pub fn run_apart<S: System>(&self, system: S) -> &Self {
        let standings = self.standings(&system);
        self.run_apart_under(system, standings)
    }

    fn run_apart_under<S: System>(&self, system: S, standings: Vec<Standings>) -> &Self {
        let lent = |source: ConfigId| match self.plays.iter().all(|play| play.lends(source)) {
            true => Ownership::Play,
            false => Ownership::World,
        };
        let billing = standings
            .iter()
            .map(|standings| Billing::of(&SystemSpec::under(&system, standings), lent))
            .find(|billing| *billing == Billing::InTurn)
            .unwrap_or(Billing::AtOnce);
        match (billing, self.plays.len()) {
            (Billing::AtOnce, 2..) => self.run_at_once(system, standings),
            _ => self.run_in_turn(system),
        }
    }

    fn run_in_turn<S: System>(&self, system: S) -> &Self {
        self.plays.iter().for_each(|play| {
            play.run(system.clone());
        });
        self
    }

    fn run_at_once<S: System>(&self, system: S, standings: Vec<Standings>) -> &Self {
        let spec = SystemSpec::shared(&system);
        let cues = self
            .plays
            .iter()
            .map(|play| Cue {
                world: play.world,
                totals: &play.totals,
            })
            .collect::<Vec<_>>();
        let passing = Passing::open(&cues, [spec.as_ref()]);
        self.scenes(&system, standings, &cues, &passing)
            .into_iter()
            .for_each(|scene| {
                Chain::on(scene.opening.world)
                    .rows_under(system.clone(), &scene.standings)
                    .launch_at_once(scene.instances);
            });
        passing.close();
        self
    }

    fn scenes<S: System>(
        &self,
        system: &S,
        standings: Vec<Standings>,
        cues: &[Cue<'_>],
        passing: &Passing<'_>,
    ) -> Vec<Scene<'p, 'a>> {
        self.plays.iter().zip(cues).zip(standings).enumerate().fold(
            Vec::<Scene<'p, 'a>>::new(),
            |mut scenes, (at, ((play, cue), standings))| {
                let cast = Cast::under(system, &standings);
                let spec = cast.spec.as_ref();
                let instance = Instance::counting([cue.items(spec)])
                    .holding(play.sourced(spec))
                    .holding(passing.arguments(at, [spec]));
                let staged = |scene: &&mut Scene<'p, 'a>| {
                    let opening = scene.opening;
                    scene.cast.key == cast.key
                        && (S::QUERY_WORK.is_empty()
                            || opening.world.query_mode(spec.lanes, S::QUERY_WORK)
                                == play.world.query_mode(spec.lanes, S::QUERY_WORK))
                        && opening.lends_like(play, spec)
                        && opening.world.shares_stage(cue.world, &cast)
                };
                match scenes.iter_mut().find(staged) {
                    Some(scene) => scene.instances.push(instance),
                    None => scenes.push(Scene {
                        opening: play,
                        standings,
                        cast,
                        instances: vec![instance],
                    }),
                }
                scenes
            },
        )
    }

    pub fn list<L: List>(&self) -> Vec<StreamStore> {
        self.plays.iter().map(|play| play.list::<L>()).collect()
    }

    pub fn hand_over<L: List>(&self, rows: impl IntoIterator<Item = StreamStore>) -> &Self {
        self.plays.iter().zip(rows).for_each(|(play, rows)| {
            play.hand_over::<L>(rows);
        });
        self
    }

    pub fn pool<S: Tally>(&self, device: &Device) -> Pooled<S> {
        Totals::pooled(device, self.plays.iter().map(|play| &play.totals))
    }

    pub fn pack<L: List>(&self) -> &Self {
        match self.plays.as_slice() {
            [] => self,
            [first, ..] => {
                let device = &first.world.device;
                self.hand_over::<Packed<L>>(pack::<L::Row>(device, &self.list::<L>()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Play;
    use crate::{
        list::{List, Listed, Listing, Packed},
        operator::harvest,
        parameters,
        parameters::Parameters,
        record,
        schedule::{CompiledSchedule, Schedule},
        stream::Counts,
        system,
        system::{RowId, System},
        table,
        table::{At, ColumnMarker, Extents, Key, KeyCount, Ref, Table, TableName},
        tally::{Columns, Fill, Pooled, Post, Sheet, Sums, Tally},
        world::{TableStore, World},
    };
    use anyhow::Result;
    use bad_econ_compute::{
        Device,
        gpu::profiling::Metering,
        storage::{layout::decode, words::ticks},
        system::{AccessScope, ConfigId, Footing, Reach, SystemSpec, Touch, Tracing},
        testing::device,
    };
    use cubecl::prelude::*;
    use std::sync::Arc;

    const COOKS: usize = 7;
    const PRICES: [u32; 4] = [3, 500, 20, 8];
    const GUESTS: [usize; 4] = [130, 1, 0, 4000];

    struct Guest;

    impl TableName for Guest {
        const NAME: &'static str = "Guest";
    }

    #[table]
    pub struct Cook {
        paid: u32,
        dishes: u32,
    }

    #[record]
    pub struct Dish {
        guest: u32,
        price: u32,
    }

    struct Dishes;
    struct Bills;
    struct Spending;

    impl List for Dishes {
        type Row = Dish;
    }

    impl Tally for Bills {
        type By = Cook;
    }

    impl Sheet for Spending {
        const COLUMNS: usize = 2;
    }

    #[parameters]
    struct Menu {
        tip: f32,
        price: u32,
    }

    #[system(over = Guest)]
    fn order_dishes(
        id: RowId,
        menu: Menu,
        mut dishes: Listing<Dishes>,
        mut bills: Post<Bills>,
        mut spending: Fill<Spending>,
    ) {
        let price = menu.price + id.row + u32::cast_from(menu.tip);
        if !id.row.is_multiple_of(3) {
            dishes.list(Dish {
                guest: id.row,
                price,
            });
            bills.post(id.row % comptime!(COOKS as u32), price, 1u32);
        }
        spending.fill(0u32, ticks(price, 0));
        spending.fill(1u32, ticks(1u32, 0u32));
    }

    #[system(over = Cook)]
    fn pay_cooks(mut cook: CookRow, bills: Sums<Bills>, spending: Columns<Spending>) {
        let row = cook.id().row();
        let guests = spending.total(1u32).extract(0usize);
        let paid = cook.paid() * 31 + bills.first(row) + guests;
        cook.set_paid(paid);
        cook.set_dishes(bills.second(row));
    }

    #[system(over = Listed<Dishes>)]
    fn bill_again(id: RowId, menu: Menu, dishes: Listed<Dishes>, mut bills: Post<Bills>) {
        if dishes.holds(id.row) {
            let dish = dishes.at(id.row);
            let cook = dish.guest % comptime!(COOKS as u32);
            bills.post(cook, dish.price * menu.price, 1u32);
        }
    }

    #[table]
    pub struct Evening {
        bills: u32,
    }

    #[system(over = Cook)]
    fn pay_for_every_evening(mut cook: CookRow, evenings: Evenings, bills: Sums<Bills>) {
        let row = cook.id().row();
        let mut paid = 0u32;
        let mut dishes = 0u32;
        for evening in 0..evenings.count() {
            let first = evenings.at(Ref::<Evening>::new(evening)).bills();
            paid = paid * 31 + bills.first(first + row);
            dishes += bills.second(first + row);
        }
        cook.set_paid(paid);
        cook.set_dishes(dishes);
    }

    fn paid_for_every_evening(
        device: &Device,
        pool: impl Fn(&[Play<'_>]) -> Pooled<Bills>,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let worlds = restaurants(device);
        let pooled = pool(&evenings(&worlds));
        let held = TableStore::filled::<Evening, EveningMirror, _>(
            device,
            pooled.firsts.clone(),
            |evenings, row, first| evenings.set_bills(row, first),
        );
        let closing = worlds[0].beside([held]);
        Play::new(&closing)
            .hand_over_sums(&pooled)
            .run(pay_for_every_evening);
        let cooks = worlds[0].read::<Cook>()?;
        Ok((0..COOKS)
            .map(|cook| (cooks.paid(cook), cooks.dishes(cook)))
            .unzip())
    }

    #[test]
    fn one_rule_reads_the_sums_of_every_play_on_gpu() -> Result<()> {
        let device = device(64)?;
        let expected = (0..COOKS)
            .map(|cook| {
                GUESTS
                    .iter()
                    .zip(PRICES)
                    .map(|(&guests, price)| {
                        let dishes = (0..guests)
                            .filter(|guest| guest % 3 != 0 && guest % COOKS == cook)
                            .map(|guest| price + guest as u32 + 2);
                        [dishes.clone().sum::<u32>(), dishes.count() as u32]
                    })
                    .fold((0u32, 0), |(paid, all), [sum, dishes]| {
                        (paid.wrapping_mul(31).wrapping_add(sum), all + dishes)
                    })
            })
            .unzip();
        let together = paid_for_every_evening(&device, |plays| {
            Play::together(plays).run(order_dishes).pool(&device)
        })?;
        let in_turn = paid_for_every_evening(&device, |plays| {
            plays.iter().for_each(|play| {
                play.run(order_dishes);
            });
            Play::together(plays).pool(&device)
        })?;
        assert_eq!(together, expected);
        assert_eq!(in_turn, expected);
        let nothing = paid_for_every_evening(&device, |_| Play::together([]).pool(&device))?;
        assert_eq!(nothing, (vec![0; COOKS], vec![0; COOKS]));
        Ok(())
    }

    #[system(over = Guest)]
    fn order_again(id: RowId, evenings: Evenings, mut dishes: Listing<Dishes>) {
        if id.row < evenings.count() {
            dishes.list(Dish {
                guest: id.row,
                price: evenings.at(Ref::<Evening>::new(id.row)).bills(),
            });
        }
    }

    #[test]
    fn worlds_beside_one_another_share_what_they_have_in_common_on_gpu() -> Result<()> {
        const DINERS: usize = 130;
        const BILLS: [&[u32]; 2] = [&[40], &[7, 8, 9]];
        let device = device(64)?;
        let world = World::holding(
            &device,
            [
                TableStore::cleared::<Cook>(&device, COOKS),
                TableStore::numbered::<Guest>(&device, DINERS),
            ],
        );
        let worlds = BILLS.map(|bills| {
            let evenings = TableStore::filled::<Evening, EveningMirror, _>(
                &device,
                bills.iter().copied(),
                |evenings, row, bills| evenings.set_bills(row, bills),
            );
            world.beside([evenings])
        });
        let plays = evenings(&worlds);
        let together = Play::together(&plays);
        device.meter.start(Metering::Launches);
        together.run(order_dishes);
        assert_eq!(device.meter.costs()["order_dishes"].launches, 1);
        plays[1].run(pay_cooks);
        together.run(order_again);
        assert_eq!(device.meter.costs()["order_again"].launches, 2);
        let cooks = world.read::<Cook>()?;
        let served = (0..COOKS).map(|cook| cooks.dishes(cook)).sum::<u32>();
        assert_eq!(
            served as usize,
            (0..DINERS).filter(|row| row % 3 != 0).count()
        );
        assert!(!world.tables.contains_key(Evening::NAME));
        together
            .list::<Dishes>()
            .iter()
            .zip(BILLS)
            .try_for_each(|(dishes, bills)| {
                let ordered = harvest::<Dish>(&device, dishes)?
                    .into_iter()
                    .map(|placed| (placed.record.guest, placed.record.price));
                assert!(ordered.eq((0..).zip(bills.iter().copied())));
                Ok(())
            })
    }

    fn restaurants(device: &Device) -> [World; 4] {
        let cooks = TableStore::cleared::<Cook>(device, COOKS);
        GUESTS.map(|guests| {
            let guests = TableStore::numbered::<Guest>(device, guests);
            World::holding(device, [cooks.clone(), guests])
        })
    }

    fn evenings(worlds: &[World]) -> Vec<Play<'_>> {
        worlds
            .iter()
            .zip(PRICES)
            .map(|(world, price)| Play::new(world).tune(Menu { tip: 2.75, price }))
            .collect()
    }

    #[derive(Debug, PartialEq)]
    struct Takings {
        paid: Vec<u32>,
        dishes: Vec<Vec<DishHost>>,
        spending: Vec<Vec<u64>>,
    }

    impl Takings {
        fn of(worlds: &[World], plays: &[Play<'_>]) -> Result<Self> {
            let device = &worlds[0].device;
            let cooks = worlds[0].read::<Cook>()?;
            let packed = Play::together(plays)
                .pack::<Dishes>()
                .list::<Packed<Dishes>>();
            Ok(Self {
                paid: (0..COOKS).map(|cook| cooks.paid(cook)).collect(),
                dishes: packed
                    .iter()
                    .map(|packed| {
                        let counts = Counts {
                            words: packed.words.clone(),
                        };
                        packed.download::<Dish>(device, &counts)
                    })
                    .collect::<Result<_>>()?,
                spending: plays
                    .iter()
                    .map(|play| Ok(decode(&device.read(&play.sheet::<Spending>())?)))
                    .collect::<Result<_>>()?,
            })
        }
    }

    #[test]
    fn plays_run_together_write_what_they_write_in_turn_on_gpu() -> Result<()> {
        let device = device(64)?;
        let alone = restaurants(&device);
        let in_turn = evenings(&alone);
        in_turn.iter().for_each(|play| {
            play.run(order_dishes);
        });
        in_turn.iter().for_each(|play| {
            play.run(pay_cooks);
        });
        in_turn.iter().for_each(|play| {
            play.run(bill_again).run(pay_cooks);
        });
        let shared = restaurants(&device);
        let plays = evenings(&shared);
        let together = Play::together(&plays);
        device.meter.start(Metering::Launches);
        together.run(order_dishes);
        let launches = |system: &str| {
            let costs = device.meter.costs();
            costs.get(system).map_or(0, |cost| cost.launches)
        };
        assert_eq!(launches("order_dishes"), 1);
        together.run(pay_cooks);
        assert_eq!(launches("pay_cooks"), PRICES.len() as u64);
        together.run(bill_again);
        assert_eq!(launches("bill_again"), 1);
        together.run(pay_cooks);
        let expected = Takings::of(&alone, &in_turn)?;
        assert_eq!(expected.dishes[3].len(), GUESTS[3] - GUESTS[3].div_ceil(3));
        assert_eq!(expected.dishes[0][1].price, 3 + 2 + 2);
        assert_eq!(expected.spending[3][1], GUESTS[3] as u64);
        assert_eq!(Takings::of(&shared, &plays)?, expected);
        Ok(())
    }

    pub struct Course;

    impl Key for Course {
        const COUNT: KeyCount = KeyCount::Named("courses");
    }

    #[table]
    pub struct Plate {
        portion: Indexed<Course, u32>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Serving {
        Single,
        Double,
    }

    #[parameters]
    struct Helping {
        #[cube(comptime)]
        serving: Serving,
        course: u32,
    }

    #[system(over = Plate)]
    fn serve(mut plate: PlateRow, helping: Helping) {
        let portion = match comptime!(helping.serving) {
            Serving::Single => 1u32,
            Serving::Double => 2u32,
        };
        let row = plate.id().row();
        plate.set_portion(
            At::<Course>::new(helping.course),
            portion * (row + helping.course),
        );
    }

    struct Portions;

    impl Sheet for Portions {}

    #[system(over = Plate)]
    fn weigh(plate: PlateRow, helping: Helping, mut portions: Fill<Portions>) {
        let portion = plate.portion(At::<Course>::new(helping.course));
        portions.fill(0u32, ticks(portion, 0));
    }

    #[test]
    fn plays_that_keep_apart_write_one_table_at_once_on_gpu() -> Result<()> {
        const PLATES: usize = 300;
        let servings = [
            Serving::Single,
            Serving::Double,
            Serving::Single,
            Serving::Single,
        ];
        let device = device(64)?;
        let extents = Extents::default().with("courses", servings.len() as u32);
        let plates = TableStore::new(&device, Arc::new(Plate::schema()), &extents, PLATES);
        let world = World::holding(&device, [plates.clone()]);
        let plays = servings
            .iter()
            .enumerate()
            .map(|(course, &serving)| {
                Play::new(&world).tune(Helping {
                    serving,
                    course: course as u32,
                })
            })
            .collect::<Vec<_>>();
        device.meter.start(Metering::Launches);
        Play::together(&plays).run_apart(serve).run(weigh);
        let costs = device.meter.costs();
        assert_eq!(costs["serve"].launches, 2);
        assert_eq!(costs["weigh"].launches, 2);
        let portions = device.read(&plates.column(plate::portion::ID))?;
        plays
            .iter()
            .zip(servings)
            .enumerate()
            .try_for_each(|(course, (play, serving))| {
                let expected = |row: usize| match serving {
                    Serving::Single => row + course,
                    Serving::Double => 2 * (row + course),
                };
                let served = &portions[course * plates.stride..][..PLATES];
                (0..PLATES).for_each(|row| {
                    assert_eq!(served[row] as usize, expected(row), "course {course}");
                });
                let weighed = decode(&device.read(&play.sheet::<Portions>())?);
                assert_eq!(weighed, [(0..PLATES).map(expected).sum::<usize>() as u64]);
                Ok(())
            })
    }

    #[test]
    fn a_row_that_is_not_mutable_is_only_read() {
        assert_eq!(serve.spec().scope, AccessScope::Everything);
        assert_eq!(weigh.spec().scope, AccessScope::Reads);
        assert_eq!(Footing::of(&weigh.spec()), Footing::OwnBuffers);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Hand {
        Left,
        Right,
    }

    #[table]
    pub struct Glove {
        left: u32,
        right: u32,
    }

    #[parameters]
    struct Fitting {
        #[cube(comptime)]
        hand: Hand,
        size: u32,
    }

    #[system(over = Glove)]
    fn fit(mut glove: GloveRow, fitting: Fitting) {
        let row = glove.id().row();
        match comptime!(fitting.hand) {
            Hand::Left => glove.set_left(row + fitting.size),
            Hand::Right => glove.set_right(row * fitting.size),
        }
    }

    #[table]
    pub struct Drawer {
        spare: u32,
    }

    #[system(over = Glove)]
    fn mend(mut glove: GloveRow, drawers: ComptimeOption<Drawers>) {
        #[comptime]
        match &drawers {
            ComptimeOption::Some(drawers) => {
                let spare = drawers.at(Ref::<Drawer>::new(0u32)).spare();
                glove.set_left(spare);
            }
            ComptimeOption::None => glove.set_right(7u32),
        }
    }

    #[test]
    fn a_rule_is_traced_with_and_without_a_table_it_can_do_without_on_gpu() -> Result<()> {
        let device = device(64)?;
        let bare = gloves(&device);
        Play::new(&bare).run(mend);
        assert_eq!(fitted(&bare)?, vec![(0, 7); GLOVES]);
        let furnished = World::holding(
            &device,
            [
                TableStore::cleared::<Glove>(&device, GLOVES),
                TableStore::cleared::<Drawer>(&device, 1),
            ],
        );
        Play::new(&furnished).run(mend);
        assert_eq!(fitted(&furnished)?, vec![(0, 0); GLOVES]);
        Ok(())
    }

    const GLOVES: usize = 300;

    fn fitting(hand: Hand) -> Fitting {
        Fitting {
            hand,
            size: match hand {
                Hand::Left => 3,
                Hand::Right => 5,
            },
        }
    }

    fn gloves(device: &Device) -> World {
        World::holding(device, [TableStore::cleared::<Glove>(device, GLOVES)])
    }

    fn written(world: &World, hand: Hand) -> Vec<Touch> {
        let play = Play::new(world).tune(fitting(hand));
        SystemSpec::under(&fit, &play.standings(&fit))
            .writes
            .clone()
    }

    fn fitted(world: &World) -> Result<Vec<(u32, u32)>> {
        let gloves = world.read::<Glove>()?;
        Ok((0..GLOVES)
            .map(|row| (gloves.left(row), gloves.right(row)))
            .collect())
    }

    fn worn(hands: &[Hand]) -> Vec<(u32, u32)> {
        (0..GLOVES as u32)
            .map(|row| {
                let left = hands.contains(&Hand::Left).then_some(row + 3);
                let right = hands.contains(&Hand::Right).then_some(row * 5);
                (left.unwrap_or(0), right.unwrap_or(0))
            })
            .collect()
    }

    #[test]
    fn a_rule_is_traced_apart_under_each_comptime_input_on_gpu() -> Result<()> {
        let device = device(64)?;
        let traced = gloves(&device);
        let touched = |name| Touch {
            column: crate::table::ColumnId {
                table: Glove::NAME,
                name,
            },
            reach: Reach::Own,
        };
        assert_eq!(written(&traced, Hand::Left), [touched("left")]);
        assert_eq!(written(&traced, Hand::Right), [touched("right")]);
        Play::new(&traced).tune(fitting(Hand::Right)).run(fit);
        assert_eq!(fitted(&traced)?, worn(&[Hand::Right]));
        Play::new(&traced).tune(fitting(Hand::Left)).run(fit);
        assert_eq!(fitted(&traced)?, worn(&[Hand::Left, Hand::Right]));
        let together = gloves(&device);
        let plays = [Hand::Left, Hand::Right].map(|hand| Play::new(&together).tune(fitting(hand)));
        device.meter.start(Metering::Launches);
        Play::together(&plays).run_apart(fit);
        assert_eq!(device.meter.costs()["fit"].launches, 2);
        assert_eq!(fitted(&together)?, worn(&[Hand::Left, Hand::Right]));
        let spec = SystemSpec::shared(&fit);
        assert_eq!(
            spec.tracing,
            Tracing::Awaiting(vec![ConfigId::of::<Fitting>()])
        );
        assert_eq!(spec.scope, AccessScope::Everything);
        Ok(())
    }

    #[test]
    fn a_comptime_input_supplied_again_is_traced_again_on_gpu() -> Result<()> {
        let device = device(64)?;
        let mut world = gloves(&device);
        let touched = |name| {
            vec![Touch {
                column: crate::table::ColumnId {
                    table: Glove::NAME,
                    name,
                },
                reach: Reach::Own,
            }]
        };
        let writes = |play: &Play<'_>| {
            SystemSpec::under(&fit, &play.standings(&fit))
                .writes
                .clone()
        };
        let play = Play::new(&world).tune(fitting(Hand::Left));
        assert_eq!(writes(&play), touched("left"));
        assert_eq!(writes(&play), touched("left"));
        play.lend::<Fitting>(|| Parameters::launch(fitting(Hand::Right)));
        assert_eq!(writes(&play), touched("right"));
        drop(play);
        world.tune(fitting(Hand::Left));
        assert_eq!(writes(&Play::new(&world)), touched("left"));
        world.tune(fitting(Hand::Right));
        assert_eq!(writes(&Play::new(&world)), touched("right"));
        Ok(())
    }

    #[test]
    fn a_schedule_refuses_a_comptime_input_changed_after_it_was_traced_on_gpu() -> Result<()> {
        let device = device(64)?;
        let mut world = gloves(&device);
        world.tune(fitting(Hand::Left));
        let mut schedule = Schedule::<World>::default();
        schedule.stage("fit", fit);
        let compiled = schedule.compile(&world)?;
        compiled.run(&mut world)?;
        assert_eq!(fitted(&world)?, worn(&[Hand::Left]));
        world.tune(fitting(Hand::Right));
        let refused = compiled.run(&mut world).unwrap_err().to_string();
        assert!(
            refused.starts_with("fit was traced under other comptime inputs"),
            "{refused}"
        );
        assert_eq!(fitted(&world)?, worn(&[Hand::Left]));
        Ok(())
    }

    #[system(over = Glove)]
    fn polish(mut glove: GloveRow) {
        let row = glove.id().row();
        glove.set_right(row * 7);
    }

    fn fitted_and_polished(device: &Device) -> Result<(World, CompiledSchedule)> {
        let mut world = gloves(device);
        world.tune(fitting(Hand::Left));
        let mut schedule = Schedule::<World>::default();
        schedule.stage("fit", fit).stage("polish", polish);
        let compiled = schedule.compile(&world)?;
        compiled.run(&mut world)?;
        Ok((world, compiled))
    }

    #[test]
    fn traced_rules_that_write_other_columns_share_a_launch_on_gpu() -> Result<()> {
        let device = device(64)?;
        let (world, compiled) = fitted_and_polished(&device)?;
        assert_eq!(compiled.groups(), [vec!["fit", "polish"]]);
        assert_eq!(
            fitted(&world)?,
            (0..GLOVES as u32)
                .map(|row| (row + 3, row * 7))
                .collect::<Vec<_>>()
        );
        Ok(())
    }
}
