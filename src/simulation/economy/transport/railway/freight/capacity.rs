use super::super::routing::RouteWalk;
use super::owners::ShareTotal;
use super::*;

#[derive(CubeType)]
pub(super) struct WordBalance<'a> {
    words: &'a mut [u32],
    offset: usize,
}

#[cube]
impl<'a> WordBalance<'a> {
    pub(super) fn at(words: &'a mut [u32], offset: usize) -> Self {
        WordBalance::<'a> { words, offset }
    }

    pub(super) fn load(&self) -> Ticks {
        ticks(self.words[self.offset], self.words[self.offset + 1])
    }

    pub(super) fn store(&mut self, amount: Ticks) {
        self.words[self.offset] = amount.extract(LOW_WORD);
        self.words[self.offset + 1] = amount.extract(HIGH_WORD);
    }

    pub(super) fn accrue(&mut self, total: &ShareTotal, control: &mut [u32]) {
        let sum = plus(self.load(), total.value);
        self.store(sum.value);
        if (total.overflow | u32::cast_from(!sum.faults.is_empty())) != 0 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
    }
}

const TRACKED_REGIONS: u32 = 16;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreightFit { Tracking = 0, Allowed = 1, Denied = 2, Exhaustive = 3 }
}

#[derive(CubeType)]
pub(super) struct CapacityRequest<'a> {
    config: &'a EconomyConfig,
    resources: &'a [u32],
    path: &'a FreightRoute,
    quantity: Ticks,
    sender: u32,
    deposit: Ticks,
}

#[cube]
impl<'a> CapacityRequest<'a> {
    pub(super) fn new(
        config: &'a EconomyConfig,
        resources: &'a [u32],
        path: &'a FreightRoute,
        quantity: Ticks,
        sender: u32,
        deposit: Ticks,
    ) -> Self {
        CapacityRequest::<'a> {
            config,
            resources,
            path,
            quantity,
            sender,
            deposit,
        }
    }

    fn available(&self, resource: u32) -> Ticks {
        load_tick_pair(
            self.resources,
            resource as usize * RESOURCE_WORDS,
            comptime!(ResourceWords::BALANCE),
        )
    }

    fn funded(&self, control: &mut [u32]) -> bool {
        !lt(
            self.available(self.sender),
            positive(
                times(self.quantity, self.path.fee).record(control),
                self.deposit,
            ),
        )
    }

    fn walk_regions(&self, initial: u32, upper: Ticks) -> u32 {
        let mut state = initial;
        let mut walk = RouteWalk::new(self.path);
        let mut record = u32::new(comptime!(i64::from(u32::MAX)));
        if state == code_word::<FreightFit>(FreightFit::Tracking) {
            record = walk.next_region(&self.config.railway);
        }
        while record < self.config.railway.region_count
            && state == code_word::<FreightFit>(FreightFit::Tracking)
        {
            let stock = self.available(self.config.actors + record);
            state = select(
                lt(stock, self.quantity),
                code_word::<FreightFit>(FreightFit::Denied),
                select(
                    lt(stock, upper),
                    code_word::<FreightFit>(FreightFit::Exhaustive),
                    code_word::<FreightFit>(FreightFit::Tracking),
                ),
            );
            record = walk.next_region(&self.config.railway);
        }
        state
    }

    pub(super) fn fits_tracked(&self, control: &mut [u32]) -> bool {
        let funded = self.funded(control);
        let upper = times(self.quantity, self.config.railway.nodes).record(control);
        let mut state = select(
            funded,
            select(
                self.quantity.extract(HIGH_WORD) == 0,
                code_word::<FreightFit>(FreightFit::Tracking),
                code_word::<FreightFit>(FreightFit::Exhaustive),
            ),
            code_word::<FreightFit>(FreightFit::Denied),
        );
        let mut records = Array::<u32>::new(comptime!(TRACKED_REGIONS as usize));
        let mut counts = Array::<u32>::new(comptime!(TRACKED_REGIONS as usize));
        let mut tracked = 0u32;
        let mut walk = RouteWalk::new(self.path);
        let mut record = u32::new(comptime!(i64::from(u32::MAX)));
        if state == code_word::<FreightFit>(FreightFit::Tracking) {
            record = walk.next_region(&self.config.railway);
        }
        while record < self.config.railway.region_count
            && state == code_word::<FreightFit>(FreightFit::Tracking)
        {
            let mut slot = tracked;
            for index in 0..tracked {
                if records[index as usize] == record {
                    slot = index;
                }
            }
            state = select(
                slot < TRACKED_REGIONS,
                code_word::<FreightFit>(FreightFit::Tracking),
                code_word::<FreightFit>(FreightFit::Exhaustive),
            );
            if state == code_word::<FreightFit>(FreightFit::Tracking) {
                if slot == tracked {
                    records[slot as usize] = record;
                    counts[slot as usize] = 0;
                    tracked += 1;
                }
                counts[slot as usize] += 1;
                let required = times(self.quantity, counts[slot as usize]).record(control);
                let stock = self.available(self.config.actors + record);
                state = select(
                    lt(stock, upper) && lt(stock, required),
                    code_word::<FreightFit>(FreightFit::Denied),
                    code_word::<FreightFit>(FreightFit::Tracking),
                );
                record = walk.next_region(&self.config.railway);
            }
        }
        state = select(
            state == code_word::<FreightFit>(FreightFit::Tracking),
            code_word::<FreightFit>(FreightFit::Allowed),
            state,
        );
        let mut allowed = state == code_word::<FreightFit>(FreightFit::Allowed);
        if state == code_word::<FreightFit>(FreightFit::Exhaustive) {
            allowed = self.fits_exhaustive(control);
        }
        allowed
    }

    pub(super) fn fits(&self, control: &mut [u32]) -> bool {
        let nodes = self.config.railway.nodes;
        let mut state = code_word::<FreightFit>(FreightFit::Exhaustive);
        if self.quantity.extract(HIGH_WORD) == 0
            && self.path.carrier < self.config.railway.company_count
            && self.path.origin < nodes
            && self.path.destination < nodes
        {
            let funded = self.funded(control);
            let original_upper = times(self.quantity, nodes).record(control);
            let base = self.config.railway.route_cell(
                self.path.carrier,
                self.path.origin,
                self.path.destination,
            );
            let visits = self
                .config
                .railway
                .routes
                .get(base + RouteCell::VISITS as u32);
            let upper = minimum(original_upper, times(self.quantity, visits).record(control));
            state = self.walk_regions(
                select(
                    funded,
                    select(
                        visits > 0,
                        code_word::<FreightFit>(FreightFit::Tracking),
                        code_word::<FreightFit>(FreightFit::Exhaustive),
                    ),
                    code_word::<FreightFit>(FreightFit::Denied),
                ),
                upper,
            );
        }
        let mut allowed = state == code_word::<FreightFit>(FreightFit::Tracking);
        if state == code_word::<FreightFit>(FreightFit::Exhaustive) {
            allowed = self.fits_tracked(control);
        }
        allowed
    }

    pub(super) fn fits_exhaustive(&self, control: &mut [u32]) -> bool {
        let mut allowed = self.funded(control);
        let mut walk = RouteWalk::new(self.path);
        let mut record = walk.next_region(&self.config.railway);
        let upper = times(self.quantity, self.config.railway.nodes).record(control);
        while record < self.config.railway.region_count && allowed {
            let stock = self.available(self.config.actors + record);
            if lt(stock, upper) {
                let required = times(
                    self.quantity,
                    self.path.visits(&self.config.railway, record),
                )
                .record(control);
                allowed = !lt(stock, required);
            }
            record = walk.next_region(&self.config.railway);
        }
        allowed
    }
}
#[cube]
impl FreightSettlementInput {
    pub(super) fn budget(&self, resource: u32) -> Ticks {
        load_tick_pair(
            &self.resources,
            resource as usize * RESOURCE_WORDS,
            comptime!(ResourceWords::BALANCE),
        )
    }

    pub(super) fn reset_resource(&mut self, id: u32) {
        if id < self.config.actors + self.config.railway.region_count {
            for offset in ResourceWords::REQUESTED..RESOURCE_WORDS {
                self.resources[id as usize * RESOURCE_WORDS + offset] = 0;
            }
        }
    }

    pub(super) fn release_resource(&mut self, id: u32) {
        let actors = self.config.actors;
        let resources = actors + self.config.railway.region_count;
        let base = id as usize * RESOURCE_WORDS;
        if id < resources {
            let available = self.budget(id);
            let used = load_tick_pair(&self.resources, base, comptime!(ResourceWords::CONSUMED));
            WordBalance::at(&mut self.resources, base + ResourceWords::BALANCE)
                .store(minus(available, used));
        }
        if id >= actors && id < resources {
            let region = id - actors;
            let capacity = RegionalCapacity::new(&self.config.railway, region);
            let available = self.budget(id);
            let mut ledger = Ledger::new(&self.state, &self.config);
            capacity.set(
                &mut ledger,
                comptime!(RailCapacityField::Available),
                available,
            );
            let level = capacity.level(&ledger);
            let before = plus(
                available,
                load_tick_pair(&self.resources, base, comptime!(ResourceWords::CONSUMED)),
            )
            .value;
            let used = minus(times32(level, self.config.railway.units_per_level), before);
            let wanted = claims::saturated_sum(
                used,
                maximum(
                    claims::demand(
                        &self.resources,
                        base + ResourceWords::REQUESTED,
                        base + ResourceWords::REQUEST_OVERFLOW,
                    ),
                    claims::demand(
                        &self.resources,
                        base + ResourceWords::PREFERRED,
                        base + ResourceWords::PREFERRED_OVERFLOW,
                    ),
                ),
            );
            let previous = capacity.value(&ledger, comptime!(RailCapacityField::Demand));
            capacity.set(
                &mut ledger,
                comptime!(RailCapacityField::Demand),
                maximum(previous, wanted),
            );
        }
        self.reset_resource(id);
    }
}
