use crate::*;
use bad_econ_domain::{
    calendar::{DAYS_PER_YEAR, GROWING_DAYS},
    codes::word_codes,
    enterprise::EnterpriseModel,
    food::WheatHusbandry,
};
use bad_econ_world::{
    business::{ShiftBudget, Workday, merchant},
    columns::by_product,
    stock::{each_good, produce_at_home, use_input},
    tables::{ActorRow, ActorView, FirmRow},
};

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

    pub fn funded_shifts(
        &self,
        config: &EconomyConfig,
        farm: &ActorView,
        good: u32,
        budget: &ShiftBudget,
        control: &mut [u32],
    ) -> Ticks {
        let mut funded = divide(budget.cash, budget.pay);
        if self.rotates_seasonal_wheat(good) && self.cultivating() && is_farm(farm, good) {
            let rent = times(farm.premises_rent(), self.days_to_harvest()).record(control);
            let shifts = divide(positive(budget.cash, rent), budget.customary);
            let units = farm.output_ticks().extract(LOW_WORD);
            let standing = farm.crop_work();
            let pace = comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET);
            let harvest_batch = units * pace;
            let committed = divide(standing, harvest_batch);
            let partial =
                minus(standing, times(committed, harvest_batch).record(control)).extract(LOW_WORD);
            let unreserved =
                minimum(positive(shifts, committed), ticks(u32::MAX, 0)).extract(LOW_WORD);
            let remaining_work =
                positive(times32(unreserved, pace), ticks(ceildiv(partial, units), 0));
            funded = Workday::of(config, farm).shifts_within(divide(remaining_work, pace + 1));
        }
        funded
    }

    pub fn starts(
        &self,
        config: &EconomyConfig,
        farm: &ActorView,
        good: u32,
        control: &mut [u32],
    ) -> Ticks {
        let demand = farm.demand();
        let buffered = production_target(control, demand);
        let days = self.days_to_harvest();
        let target = times(buffered, days + 365).record(control);
        let standing = farm.crop_work();
        let pending = HarvestYield::new(self).quantity(control, standing);
        let available = plus(farm.inventory(each_good(good)), pending).record(control);
        let mut required = positive(target, available);
        let mut recurring = proposed_starts(
            KernelStarts {
                coverage: u32::cast_from(config.coverage),
                demand: buffered,
                finished: farm.inventory(each_good(good)),
                pipeline: farm.pipeline(),
            },
            control,
        );
        if self.rotates_wheat(good) {
            let maximum = rotation_yield(config, farm, control);
            required = minimum(required, positive(maximum, pending));
            if self.continuous() {
                recurring = minimum(
                    recurring,
                    positive(maximum, harvested_this_year(farm, self.year)),
                );
            }
        }
        let work = divide(
            plus(
                times(required, self.growing_days).record(control),
                ticks(364, 0),
            )
            .record(control),
            365,
        );
        let remaining = max(min(days, self.growing_days), 1);
        let daily = divide_up(work, remaining, control);
        let desired = select(
            self.cultivating(),
            select(self.continuous(), recurring, daily),
            zero(),
        );
        if self.rotates_seasonal_wheat(good) && self.harvesting() {
            let pace = comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET);
            divide_up(standing, pace, control)
        } else {
            desired
        }
    }

    fn grow(&self, farm: &mut ActorRow, completed: Ticks, control: &mut [u32]) -> Ticks {
        let pending = plus(farm.crop_work(), completed).record(control);
        let ready = self.harvesting();
        let yield_ticks = if ready {
            HarvestYield::new(self).quantity(control, pending)
        } else {
            zero()
        };
        farm.set_crop_work(select(ready, zero(), pending));
        yield_ticks
    }

    fn reap(&self, farm: &mut ActorRow, completed: Ticks, control: &mut [u32]) -> Ticks {
        let standing = farm.crop_work();
        let reaped = times(
            completed,
            comptime!(WheatHusbandry::HARVEST_WORK_PER_PACKET),
        )
        .record(control);
        let left = positive(standing, reaped);
        let wheat = HarvestYield::new(self);
        let recovered = minus(
            wheat.quantity(control, standing),
            wheat.quantity(control, left),
        );
        let last_day = self.last_harvest_day();
        farm.set_crop_work(select(last_day, zero(), left));
        recovered
    }

    pub fn finish(
        &self,
        config: &EconomyConfig,
        farm: &mut ActorRow,
        good: u32,
        completed: Ticks,
        control: &mut [u32],
    ) -> FarmOutput {
        let crop = is_farm(&farm.view(), good);
        let ready = self.harvesting();
        let mut available = completed;
        if crop {
            available = if self.rotates_seasonal_wheat(good) && ready {
                self.reap(farm, completed, control)
            } else {
                self.grow(farm, completed, control)
            };
        }
        let mut unscaled = available;
        let finished = if crop
            && ready
            && config.food.wheat_kg_per_hectare > 0
            && good == good_word(Good::Grain)
        {
            let previous = harvested_this_year(&farm.view(), self.year);
            let fodder = by_product(good);
            let first_day = farm.harvest_year().extract(LOW_WORD) != self.year;
            let stored = farm.inventory(each_good(fodder));
            let carried = select(first_day, stored, zero());
            use_input(farm, fodder, stored, carried);
            let maximum = if self.rotates_wheat(good) {
                rotation_yield(config, &farm.view(), control)
            } else {
                let method = farm.active_method().extract(LOW_WORD);
                let yield_per_hectare =
                    config.food.wheat_kg_per_hectare * select(method > 0, 2u32, 1u32);
                times(hectares(&farm.view(), control), yield_per_hectare).record(control)
            };
            let remaining = positive(maximum, previous);
            unscaled = minimum(available, remaining);
            let scaled = property::scale_output(farm, unscaled, control);
            let finished = select(self.rotates_wheat(good), minimum(scaled, remaining), scaled);
            if self.rotates_wheat(good) && equal(finished, remaining) {
                farm.set_crop_work(zero());
            }
            farm.set_harvest_year(ticks(self.year, 0));
            let total = plus(
                previous,
                select(self.rotates_wheat(good), finished, unscaled),
            )
            .record(control);
            farm.set_harvested_this_year(total);
            let husbandry =
                times(finished, comptime!(WheatHusbandry::FODDER_PER_WHEAT)).record(control);
            produce_at_home(farm, fodder, husbandry);
            finished
        } else if comptime!(config.mills == MillModel::Historical)
            && good == good_word(Good::Flour)
            && !merchant(&farm.view())
        {
            available
        } else {
            property::scale_output(farm, available, control)
        };
        FarmOutput { unscaled, finished }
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

#[cube]
pub fn harvested_crop(good: u32) -> bool {
    ((1u32 << good) & comptime!(Good::CROP_MASK)) != 0
}

#[cube]
pub fn harvested(good: u32) -> bool {
    ((1u32 << good) & comptime!(Good::HARVEST_MASK)) != 0
}

#[cube]
pub fn is_farm(farm: &ActorView, good: u32) -> bool {
    harvested_crop(good) && farm.code::<EnterpriseModel>().is(EnterpriseModel::Producer)
}

#[cube]
pub fn sells_direct(farm: &ActorView, good: u32) -> bool {
    let required = ticks(comptime!(WheatHusbandry::DIRECT_MILL_HECTARES), 0);
    good == good_word(Good::Grain)
        && !lt(
            farm.occupied_plots(),
            positive(required, farm.farm_hectares()),
        )
}

#[cube]
pub fn quote_fodder(farm: &ActorView, retail: &mut FirmRow, good: u32) {
    if is_farm(farm, good) && by_product(good) > 0 {
        let price = farm.price().extract(LOW_WORD);
        retail.set_retail_quote(each_good(by_product(good)), ticks(fodder_price(price), 0));
    }
}

#[cube]
pub fn offer_wheat(
    config: &EconomyConfig,
    farm: &mut ActorRow,
    good: u32,
    day: u32,
    control: &mut [u32],
) {
    let date = CropCalendar::new(config).on(day);
    if date.rotates_seasonal_wheat(good) && is_farm(&farm.view(), good) {
        let stock = farm.inventory(each_good(good_word(Good::Grain)));
        let daily = CheckedTicks::ceiling_ratio(stock, 1, date.days_to_harvest()).record(control);
        let orders = minimum(farm.demand(), times(daily, config.coverage).record(control));
        farm.set_grain_reserve(positive(stock, maximum(daily, orders)));
    }
}

#[cube]
fn hectares(farm: &ActorView, control: &mut [u32]) -> Ticks {
    plus(farm.farm_hectares(), farm.occupied_plots()).record(control)
}

#[cube]
fn rotation_yield(config: &EconomyConfig, farm: &ActorView, control: &mut [u32]) -> Ticks {
    ratio(
        hectares(farm, control),
        config.food.wheat_kg_per_hectare * comptime!(WheatHusbandry::MARKETABLE_PARTS),
        comptime!(WheatHusbandry::GROSS_PARTS * WheatHusbandry::ROTATION_FIELDS),
    )
    .record(control)
}

#[cube]
fn harvested_this_year(farm: &ActorView, year: u32) -> Ticks {
    let previous_year = farm.harvest_year().extract(LOW_WORD);
    select(previous_year == year, farm.harvested_this_year(), zero())
}

#[derive(CubeType)]
pub struct FarmOutput {
    pub unscaled: Ticks,
    pub finished: Ticks,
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
