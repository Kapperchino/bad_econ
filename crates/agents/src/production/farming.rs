use crate::*;
use bad_econ_core::fault;
use bad_econ_domain::{
    calendar::{DAYS_PER_YEAR, GROWING_DAYS},
    codes::word_codes,
    enterprise::EnterpriseModel,
    food::WheatHusbandry,
};
use bad_econ_world::{
    business::{ShiftBudget, Workday, merchant},
    columns::{by_product, fodder_price},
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

#[value]
pub struct CropCalendar {
    harvest_start: u32,
    harvest_days: u32,
    growing_days: u32,
    wheat_rotation: bool,
}

#[value]
pub struct CropDay {
    harvest_days: u32,
    elapsed: u32,
    stage: Code<CropStage>,
    wheat_rotation: bool,
    pub growing_days: u32,
    pub year: u32,
}

#[calculation]
impl CropCalendar {
    pub fn new(config: &EconomyConfig) -> Self {
        CropCalendar {
            harvest_start: config.home.harvest_start,
            harvest_days: config.home.harvest_days,
            growing_days: min(
                const { GROWING_DAYS },
                const { DAYS_PER_YEAR } - config.home.harvest_days,
            ),
            wheat_rotation: const { config.food.commercial_wheat == WheatHusbandry::NorfolkFourCourse },
        }
    }

    pub fn paid_days(&self, good: u32) -> u32 {
        let days = self.growing_days;
        select(
            self.wheat_rotation && good == good_word(Good::Grain),
            days + ceildiv(days, const { WheatHusbandry::HARVEST_WORK_PER_PACKET }),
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
            year: day / 365 + ((day % 365 >= self.harvest_start) as u32) + 1,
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

#[calculation]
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

    pub fn inventory_target(&self, demand: Ticks) -> Ticks {
        fault::checked(times(production_target(demand), self.days_to_harvest()))
    }

    pub fn funded_shifts(
        &self,
        config: &EconomyConfig,
        farm: &ActorView,
        good: u32,
        budget: &ShiftBudget,
    ) -> Ticks {
        let mut funded = divide(budget.cash, budget.pay);
        if self.rotates_seasonal_wheat(good) && self.cultivating() && is_farm(farm, good) {
            let rent = fault::checked(times(farm.premises_rent, self.days_to_harvest()));
            let shifts = divide(positive(budget.cash, rent), budget.customary);
            let units = farm.output_ticks.extract(LOW_WORD);
            let standing = farm.crop_work;
            let pace = const { WheatHusbandry::HARVEST_WORK_PER_PACKET };
            let harvest_batch = units * pace;
            let committed = divide(standing, harvest_batch);
            let partial =
                minus(standing, fault::checked(times(committed, harvest_batch))).extract(LOW_WORD);
            let unreserved =
                minimum(positive(shifts, committed), ticks(u32::MAX, 0)).extract(LOW_WORD);
            let remaining_work =
                positive(times32(unreserved, pace), ticks(ceildiv(partial, units), 0));
            funded = Workday::of(config, farm).shifts_within(divide(remaining_work, pace + 1));
        }
        funded
    }

    pub fn starts(&self, config: &EconomyConfig, farm: &ActorView, good: u32) -> Ticks {
        let demand = farm.demand;
        let buffered = production_target(demand);
        let days = self.days_to_harvest();
        let target = fault::checked(times(buffered, days + 365));
        let standing = farm.crop_work;
        let pending = HarvestYield::new(self).quantity(standing);
        let available = fault::checked(plus(farm.inventory[each_good(good)], pending));
        let mut required = positive(target, available);
        let mut recurring = proposed_starts(KernelStarts {
            coverage: (config.coverage as u32),
            demand: buffered,
            finished: farm.inventory[each_good(good)],
            pipeline: farm.pipeline,
        });
        if self.rotates_wheat(good) {
            let maximum = rotation_yield(config, farm);
            required = minimum(required, positive(maximum, pending));
            if self.continuous() {
                recurring = minimum(
                    recurring,
                    positive(maximum, harvested_this_year(farm, self.year)),
                );
            }
        }
        let work = divide(
            fault::checked(plus(
                fault::checked(times(required, self.growing_days)),
                ticks(364, 0),
            )),
            365,
        );
        let remaining = max(min(days, self.growing_days), 1);
        let daily = fault::divide_up(work, remaining);
        let desired = select(
            self.cultivating(),
            select(self.continuous(), recurring, daily),
            zero(),
        );
        if self.rotates_seasonal_wheat(good) && self.harvesting() {
            let pace = const { WheatHusbandry::HARVEST_WORK_PER_PACKET };
            fault::divide_up(standing, pace)
        } else {
            desired
        }
    }

    fn grow(&self, farm: &mut ActorRow, completed: Ticks) -> Ticks {
        let pending = fault::checked(plus(farm.crop_work, completed));
        let ready = self.harvesting();
        let yield_ticks = if ready {
            HarvestYield::new(self).quantity(pending)
        } else {
            zero()
        };
        farm.crop_work = select(ready, zero(), pending);
        yield_ticks
    }

    fn reap(&self, farm: &mut ActorRow, completed: Ticks) -> Ticks {
        let standing = farm.crop_work;
        let reaped = fault::checked(times(
            completed,
            const { WheatHusbandry::HARVEST_WORK_PER_PACKET },
        ));
        let left = positive(standing, reaped);
        let wheat = HarvestYield::new(self);
        let recovered = minus(wheat.quantity(standing), wheat.quantity(left));
        let last_day = self.last_harvest_day();
        farm.crop_work = select(last_day, zero(), left);
        recovered
    }

    pub fn finish(
        &self,
        config: &EconomyConfig,
        farm: &mut ActorRow,
        good: u32,
        completed: Ticks,
    ) -> FarmOutput {
        let crop = is_farm(&farm.view(), good);
        let ready = self.harvesting();
        let mut available = completed;
        if crop {
            available = if self.rotates_seasonal_wheat(good) && ready {
                self.reap(farm, completed)
            } else {
                self.grow(farm, completed)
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
            let first_day = farm.harvest_year.extract(LOW_WORD) != self.year;
            let stored = farm.inventory[each_good(fodder)];
            let carried = select(first_day, stored, zero());
            use_input(farm, fodder, carried);
            let maximum = if self.rotates_wheat(good) {
                rotation_yield(config, &farm.view())
            } else {
                let method = farm.active_method.extract(LOW_WORD);
                let yield_per_hectare =
                    config.food.wheat_kg_per_hectare * select(method > 0, 2u32, 1u32);
                fault::checked(times(hectares(&farm.view()), yield_per_hectare))
            };
            let remaining = positive(maximum, previous);
            unscaled = minimum(available, remaining);
            let scaled = property::scale_output(farm, unscaled);
            let finished = select(self.rotates_wheat(good), minimum(scaled, remaining), scaled);
            if self.rotates_wheat(good) && equal(finished, remaining) {
                farm.crop_work = zero();
            }
            farm.harvest_year = ticks(self.year, 0);
            let total = fault::checked(plus(
                previous,
                select(self.rotates_wheat(good), finished, unscaled),
            ));
            farm.harvested_this_year = total;
            let husbandry =
                fault::checked(times(finished, const { WheatHusbandry::FODDER_PER_WHEAT }));
            produce_at_home(farm, fodder, husbandry);
            finished
        } else if (const { config.mills == MillModel::Historical })
            && good == good_word(Good::Flour)
            && !merchant(&farm.view())
        {
            available
        } else {
            property::scale_output(farm, available)
        };
        FarmOutput { unscaled, finished }
    }
}

#[value]
struct HarvestYield {
    multiplier: u32,
    divisor: u32,
}

#[calculation]
impl HarvestYield {
    fn new(day: &CropDay) -> Self {
        HarvestYield {
            multiplier: select(day.continuous(), 1u32, 365u32),
            divisor: max(day.growing_days, 1),
        }
    }

    fn quantity(&self, completed: Ticks) -> Ticks {
        let whole = divide(completed, self.divisor);
        let remainder = minus(completed, fault::checked(times(whole, self.divisor)));
        fault::checked(plus(
            fault::checked(times(whole, self.multiplier)),
            divide(
                fault::checked(times(remainder, self.multiplier)),
                self.divisor,
            ),
        ))
    }
}

#[calculation]
pub fn harvested_crop(good: u32) -> bool {
    ((1u32 << good) & const { Good::CROP_MASK }) != 0
}

#[calculation]
pub fn harvested(good: u32) -> bool {
    ((1u32 << good) & const { Good::HARVEST_MASK }) != 0
}

#[calculation]
pub fn is_farm(farm: &ActorView, good: u32) -> bool {
    harvested_crop(good) && farm.code::<EnterpriseModel>().is(EnterpriseModel::Producer)
}

#[calculation]
pub fn sells_direct(profiles: &Profiles<Reading>, farm: &ActorView, good: u32) -> bool {
    let firms = profiles.at(Ref::beside(farm.id())).firms();
    let required = times32(firms, const { WheatHusbandry::DIRECT_MILL_HECTARES });
    good == good_word(Good::Grain)
        && !lt(farm.occupied_plots, positive(required, farm.farm_hectares))
}

#[calculation]
pub fn quote_fodder(farm: &ActorView, retail: &mut FirmRow, good: u32) {
    if is_farm(farm, good) && by_product(good) > 0 {
        let price = farm.price.extract(LOW_WORD);
        retail.retail_quote[each_good(by_product(good))] = ticks(fodder_price(price), 0);
    }
}

#[calculation]
pub fn offer_wheat(config: &EconomyConfig, farm: &mut ActorRow, good: u32, day: u32) {
    let date = CropCalendar::new(config).on(day);
    if date.rotates_seasonal_wheat(good) && is_farm(&farm.view(), good) {
        let stock = farm.inventory[each_good(good_word(Good::Grain))];
        let daily = fault::checked(CheckedTicks::ceiling_ratio(
            stock,
            1,
            date.days_to_harvest(),
        ));
        let orders = minimum(farm.demand, fault::checked(times(daily, config.coverage)));
        farm.grain_reserve = positive(stock, maximum(daily, orders));
    }
}

#[calculation]
fn hectares(farm: &ActorView) -> Ticks {
    fault::checked(plus(farm.farm_hectares, farm.occupied_plots))
}

#[calculation]
fn rotation_yield(config: &EconomyConfig, farm: &ActorView) -> Ticks {
    fault::checked(ratio(
        hectares(farm),
        config.food.wheat_kg_per_hectare * const { WheatHusbandry::MARKETABLE_PARTS },
        const { WheatHusbandry::GROSS_PARTS * WheatHusbandry::ROTATION_FIELDS },
    ))
}

#[calculation]
fn harvested_this_year(farm: &ActorView, year: u32) -> Ticks {
    let previous_year = farm.harvest_year.extract(LOW_WORD);
    select(previous_year == year, farm.harvested_this_year, zero())
}

#[value]
pub struct FarmOutput {
    pub unscaled: Ticks,
    pub finished: Ticks,
}

#[calculation]
pub fn production_target(demand: Ticks) -> Ticks {
    divide(
        fault::checked(plus(fault::checked(times(demand, 5)), ticks(3, 0))),
        4,
    )
}
