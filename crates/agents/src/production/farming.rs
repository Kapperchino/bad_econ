use crate::*;
use bad_econ_domain::{
    RetailAccount,
    calendar::{DAYS_PER_YEAR, GROWING_DAYS},
    codes::word_codes,
    enterprise::EnterpriseModel,
    food::WheatHusbandry,
};
use bad_econ_world::columns::by_product;

word_codes! {
    #[derive(Clone, Copy)]
    enum CropStage {
        Dormant = 0,
        Growing = 1,
        Harvesting = 2,
        Continuous = 3,
    }
}

#[derive(CubeType)]
pub struct CropCalendar {
    harvest_start: u32,
    harvest_days: u32,
    growing_days: u32,
    wheat_rotation: bool,
}

#[derive(CubeType)]
pub struct CropDay {
    harvest_days: u32,
    elapsed: u32,
    stage: Code<CropStage>,
    wheat_rotation: bool,
    pub growing_days: u32,
    pub year: u32,
}

#[cube]
impl CropCalendar {
    pub fn new(config: &EconomyConfig) -> Self {
        CropCalendar {
            harvest_start: config.home.harvest_start,
            harvest_days: config.home.harvest_days,
            growing_days: min(
                comptime!(GROWING_DAYS),
                comptime!(DAYS_PER_YEAR) - config.home.harvest_days,
            ),
            wheat_rotation: comptime!(
                config.food.commercial_wheat == WheatHusbandry::NorfolkFourCourse
            ),
        }
    }

    pub fn paid_days(&self, good: u32) -> u32 {
        let days = self.growing_days;
        select(
            self.wheat_rotation && good == good_word(Good::Grain),
            days + ceildiv(days, comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET)),
            days,
        )
    }

    pub fn on(&self, day: u32) -> CropDay {
        let elapsed = (day % 365 + 365 - self.harvest_start) % 365;
        let selected = Code::<CropStage>::select(
            elapsed >= 365 - self.growing_days,
            Code::<CropStage>::of(CropStage::Growing),
            Code::<CropStage>::of(CropStage::Dormant),
        );
        let selected = Code::<CropStage>::select(
            elapsed < self.harvest_days,
            Code::<CropStage>::of(CropStage::Harvesting),
            selected,
        );
        CropDay {
            harvest_days: self.harvest_days,
            elapsed,
            year: day / 365 + u32::cast_from(day % 365 >= self.harvest_start) + 1,
            growing_days: self.growing_days,
            stage: Code::<CropStage>::select(
                self.harvest_days == 365,
                Code::<CropStage>::of(CropStage::Continuous),
                selected,
            ),
            wheat_rotation: self.wheat_rotation,
        }
    }
}

#[cube]
impl CropDay {
    fn continuous(&self) -> bool {
        self.stage.is(CropStage::Continuous)
    }

    pub fn cultivating(&self) -> bool {
        self.stage.is(CropStage::Growing) || self.continuous()
    }

    pub fn harvesting(&self) -> bool {
        self.stage.is(CropStage::Harvesting) || self.continuous()
    }

    pub fn days_to_harvest(&self) -> u32 {
        365 - self.elapsed
    }

    fn last_harvest_day(&self) -> bool {
        self.elapsed + 1 == self.harvest_days
    }

    fn rotates_wheat(&self, good: u32) -> bool {
        self.wheat_rotation && good == good_word(Good::Grain)
    }

    fn rotates_seasonal_wheat(&self, good: u32) -> bool {
        self.rotates_wheat(good) && !self.continuous()
    }

    pub fn fieldwork(&self, good: u32) -> bool {
        self.cultivating() || (self.rotates_wheat(good) && self.harvesting())
    }

    pub fn inventory_target(&self, control: &mut [u32], demand: Ticks) -> Ticks {
        times(production_target(control, demand), self.days_to_harvest()).record(control)
    }
}

#[derive(CubeType)]
struct HarvestYield {
    multiplier: u32,
    divisor: u32,
}

#[cube]
impl HarvestYield {
    fn new(day: &CropDay) -> Self {
        HarvestYield {
            multiplier: select(day.continuous(), 1u32, 365u32),
            divisor: max(day.growing_days, 1),
        }
    }

    fn quantity(&self, control: &mut [u32], completed: Ticks) -> Ticks {
        let whole = divide(completed, self.divisor);
        let remainder = minus(completed, times(whole, self.divisor).record(control));
        plus(
            times(whole, self.multiplier).record(control),
            divide(
                times(remainder, self.multiplier).record(control),
                self.divisor,
            ),
        )
        .record(control)
    }
}

#[derive(CubeType)]
pub struct FarmSite {
    actor: u32,
    good: u32,
}

#[cube]
pub fn harvested_crop(good: u32) -> bool {
    ((1u32 << good) & comptime!(Good::CROP_MASK)) != 0
}

#[cube]
pub fn harvested(good: u32) -> bool {
    ((1u32 << good) & comptime!(Good::HARVEST_MASK)) != 0
}

#[cube]
impl FarmSite {
    pub fn new(actor: u32, good: u32) -> Self {
        FarmSite { actor, good }
    }

    pub fn is_farm(&self, ledger: &Ledger<'_>) -> bool {
        harvested_crop(self.good)
            && ledger
                .code::<EnterpriseModel>(self.actor)
                .is(EnterpriseModel::Producer)
    }

    pub fn sells_direct(&self, ledger: &Ledger<'_>) -> bool {
        let required = ticks(comptime!(WheatHusbandry::DIRECT_MILL_HECTARES), 0);
        self.good == good_word(Good::Grain)
            && !lt(
                ledger.value(Field::OccupiedPlots, self.actor),
                positive(required, ledger.value(Field::FarmHectares, self.actor)),
            )
    }

    pub fn quote_fodder(&self, ledger: &mut Ledger<'_>) {
        if self.is_farm(&*ledger) && by_product(self.good) > 0 {
            let price = ledger.number(Field::Price, self.actor);
            ledger.set_number_at(
                LedgerField::retail(
                    ledger.config,
                    by_product(self.good),
                    comptime!(RetailAccount::Quote),
                ),
                self.actor,
                fodder_price(price),
            );
        }
    }

    pub fn offer_wheat(&self, ledger: &mut Ledger<'_>, control: &mut [u32], day: u32) {
        let date = CropCalendar::new(ledger.config).on(day);
        if date.rotates_seasonal_wheat(self.good) && self.is_farm(&*ledger) {
            let firm = self.actor;
            let stock = ledger.value(Field::Grain, firm);
            let daily =
                CheckedTicks::ceiling_ratio(stock, 1, date.days_to_harvest()).record(control);
            let orders = minimum(
                ledger.value(Field::Demand, firm),
                times(daily, ledger.config.coverage).record(control),
            );
            ledger.set(
                Field::GrainReserve,
                firm,
                positive(stock, maximum(daily, orders)),
            );
        }
    }

    fn hectares(&self, ledger: &Ledger<'_>, control: &mut [u32]) -> Ticks {
        plus(
            ledger.value(Field::FarmHectares, self.actor),
            ledger.value(Field::OccupiedPlots, self.actor),
        )
        .record(control)
    }

    fn rotation_yield(&self, ledger: &Ledger<'_>, control: &mut [u32]) -> Ticks {
        let config = ledger.config;
        ratio(
            self.hectares(ledger, control),
            config.food.wheat_kg_per_hectare * comptime!(WheatHusbandry::MARKETABLE_PARTS),
            comptime!(WheatHusbandry::GROSS_PARTS * WheatHusbandry::ROTATION_FIELDS),
        )
        .record(control)
    }

    fn harvested(&self, ledger: &Ledger<'_>, year: u32) -> Ticks {
        let previous_year = ledger.number(Field::HarvestYear, self.actor);
        select(
            previous_year == year,
            ledger.value(Field::HarvestedThisYear, self.actor),
            zero(),
        )
    }
}

#[derive(CubeType)]
pub struct FarmOutput {
    pub unscaled: Ticks,
    pub finished: Ticks,
}

#[derive(CubeType)]
pub struct FarmPlan<'a, 'b> {
    ledger: &'a Ledger<'b>,
    site: FarmSite,
    day: CropDay,
}

#[cube]
impl<'a, 'b> FarmPlan<'a, 'b> {
    pub fn new(ledger: &'a Ledger<'b>, site: FarmSite, day: u32) -> Self {
        let date = CropCalendar::new(ledger.config).on(day);
        FarmPlan::<'a, 'b> {
            ledger,
            site,
            day: date,
        }
    }

    pub fn funded_shifts(&self, control: &mut [u32], budget: &crate::firms::ShiftBudget) -> Ticks {
        let actor = self.site.actor;
        let ledger = self.ledger;
        let good = self.site.good;
        let mut funded = divide(budget.cash, budget.pay);
        if self.day.rotates_seasonal_wheat(good)
            && self.day.cultivating()
            && self.site.is_farm(ledger)
        {
            let rent = times(
                ledger.value(Field::PremisesRent, actor),
                self.day.days_to_harvest(),
            )
            .record(control);
            let shifts = divide(positive(budget.cash, rent), budget.customary);
            let units = ledger.number(Field::OutputTicks, actor);
            let standing = ledger.value(Field::CropWork, actor);
            let pace = comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET);
            let harvest_batch = units * pace;
            let committed = divide(standing, harvest_batch);
            let partial =
                minus(standing, times(committed, harvest_batch).record(control)).extract(LOW_WORD);
            let unreserved =
                minimum(positive(shifts, committed), ticks(u32::MAX, 0)).extract(LOW_WORD);
            let remaining_work =
                positive(times32(unreserved, pace), ticks(ceildiv(partial, units), 0));
            funded = crate::firms::Workday::of(ledger, actor)
                .shifts_within(divide(remaining_work, pace + 1));
        }
        funded
    }

    pub fn starts(&self, control: &mut [u32]) -> Ticks {
        let actor = self.site.actor;
        let ledger = self.ledger;
        let good = self.site.good;
        let config = ledger.config;
        let demand = ledger.value(Field::Demand, actor);
        let buffered = production_target(control, demand);
        let days = self.day.days_to_harvest();
        let target = times(buffered, days + 365).record(control);
        let standing = ledger.value(Field::CropWork, actor);
        let pending = HarvestYield::new(&self.day).quantity(control, standing);
        let available = plus(
            ledger.good_value(GoodAccount::Inventory, good, actor),
            pending,
        )
        .record(control);
        let mut required = positive(target, available);
        let mut recurring = proposed_starts(
            KernelStarts {
                coverage: u32::cast_from(config.coverage),
                demand: buffered,
                finished: ledger.good_value(GoodAccount::Inventory, good, actor),
                pipeline: ledger.value(Field::Pipeline, actor),
            },
            control,
        );
        if self.day.rotates_wheat(good) {
            let maximum = self.site.rotation_yield(ledger, control);
            required = minimum(required, positive(maximum, pending));
            if self.day.continuous() {
                recurring = minimum(
                    recurring,
                    positive(maximum, self.site.harvested(ledger, self.day.year)),
                );
            }
        }
        let work = divide(
            plus(
                times(required, self.day.growing_days).record(control),
                ticks(364, 0),
            )
            .record(control),
            365,
        );
        let remaining = max(min(days, self.day.growing_days), 1);
        let daily = divide_up(work, remaining, control);
        let desired = select(
            self.day.cultivating(),
            select(self.day.continuous(), recurring, daily),
            zero(),
        );
        if self.day.rotates_seasonal_wheat(good) && self.day.harvesting() {
            let pace = comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET);
            divide_up(standing, pace, control)
        } else {
            desired
        }
    }
}

#[derive(CubeType)]
pub struct FarmProduction<'a> {
    ledger: Ledger<'a>,
    site: FarmSite,
    day: CropDay,
}

#[cube]
impl<'a> FarmProduction<'a> {
    pub fn new(ledger: &'a mut Ledger<'_>, site: FarmSite, day: u32) -> Self {
        let date = CropCalendar::new(ledger.config).on(day);
        FarmProduction::<'a> {
            ledger: Ledger::new(&ledger.words, ledger.config),
            site,
            day: date,
        }
    }

    fn harvest(&mut self, control: &mut [u32], completed: Ticks) -> Ticks {
        let actor = self.site.actor;
        let ledger = &mut self.ledger;
        let pending = plus(ledger.value(Field::CropWork, actor), completed).record(control);
        let ready = self.day.harvesting();
        let yield_ticks = if ready {
            HarvestYield::new(&self.day).quantity(control, pending)
        } else {
            zero()
        };
        ledger.set(Field::CropWork, actor, select(ready, zero(), pending));
        yield_ticks
    }

    fn reap(&mut self, control: &mut [u32], completed: Ticks) -> Ticks {
        let actor = self.site.actor;
        let ledger = &mut self.ledger;
        let standing = ledger.value(Field::CropWork, actor);
        let reaped = times(
            completed,
            comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET),
        )
        .record(control);
        let left = positive(standing, reaped);
        let wheat = HarvestYield::new(&self.day);
        let recovered = minus(
            wheat.quantity(control, standing),
            wheat.quantity(control, left),
        );
        let last_day = self.day.last_harvest_day();
        ledger.set(Field::CropWork, actor, select(last_day, zero(), left));
        recovered
    }

    pub fn finish(&mut self, control: &mut [u32], completed: Ticks) -> FarmOutput {
        let actor = self.site.actor;
        let good = self.site.good;
        let config = self.ledger.config;
        let crop = self.site.is_farm(&self.ledger);
        let ready = self.day.harvesting();
        let mut available = completed;
        if crop {
            available = if self.day.rotates_seasonal_wheat(good) && ready {
                self.reap(control, completed)
            } else {
                self.harvest(control, completed)
            };
        }
        let ledger = &mut self.ledger;
        let mut unscaled = available;
        let finished = if crop
            && ready
            && config.food.wheat_kg_per_hectare > 0
            && good == good_word(Good::Grain)
        {
            let previous = self.site.harvested(&*ledger, self.day.year);
            let fodder = by_product(good);
            let first_day = ledger.number(Field::HarvestYear, actor) != self.day.year;
            let stored = ledger.good_value(GoodAccount::Inventory, fodder, actor);
            let carried = select(first_day, stored, zero());
            ledger.use_input(control, fodder, actor, stored, carried);
            let maximum = if self.day.rotates_wheat(good) {
                self.site.rotation_yield(&*ledger, control)
            } else {
                let method = ledger.number(Field::ActiveMethod, actor);
                let yield_per_hectare =
                    config.food.wheat_kg_per_hectare * select(method > 0, 2u32, 1u32);
                times(self.site.hectares(&*ledger, control), yield_per_hectare).record(control)
            };
            let remaining = positive(maximum, previous);
            unscaled = minimum(available, remaining);
            let scaled = property::PropertySite::new(actor).scale_output(ledger, control, unscaled);
            let finished = select(
                self.day.rotates_wheat(good),
                minimum(scaled, remaining),
                scaled,
            );
            if self.day.rotates_wheat(good) && equal(finished, remaining) {
                ledger.set_number(Field::CropWork, actor, 0);
            }
            ledger.set_number(Field::HarvestYear, actor, self.day.year);
            let total = plus(
                previous,
                select(self.day.rotates_wheat(good), finished, unscaled),
            )
            .record(control);
            ledger.set(Field::HarvestedThisYear, actor, total);
            let husbandry =
                times(finished, comptime!(WheatHusbandry::FODDER_PER_WHEAT)).record(control);
            ledger.produce_at_home(control, fodder, actor, husbandry);
            finished
        } else if comptime!(config.mills == MillModel::Historical)
            && good == good_word(Good::Flour)
            && !crate::firms::merchant(&*ledger, actor)
        {
            available
        } else {
            property::PropertySite::new(actor).scale_output(ledger, control, available)
        };
        FarmOutput { unscaled, finished }
    }
}

#[cube]
pub fn fodder_price(wheat: u32) -> u32 {
    max(
        wheat * comptime!(WheatHusbandry::FODDER_PRICE_THIRDS) / 3,
        1u32,
    )
}

#[cube]
pub fn production_target(control: &mut [u32], demand: Ticks) -> Ticks {
    divide(
        plus(times(demand, 5).record(control), ticks(3, 0)).record(control),
        4,
    )
}
