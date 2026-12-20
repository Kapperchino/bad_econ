use super::{
    super::routing::{RouteWalk, route_to},
    accounts::{purse, track},
    *,
};

const TRACKED_REGIONS: u32 = 16;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreightFit { Tracking = 0 => TRACKING, Denied = 1 => DENIED, Exhaustive = 2 => EXHAUSTIVE }
}

#[derive(CubeType)]
pub struct CapacityRequest<'a> {
    config: &'a EconomyConfig,
    map: &'a RailMap,
    limits: &'a Limits,
    path: &'a FreightRoute,
    quantity: Ticks,
    sender: u32,
    deposit: Ticks,
}

#[cube]
impl<'a> CapacityRequest<'a> {
    pub fn new(
        config: &'a EconomyConfig,
        map: &'a RailMap,
        limits: &'a Limits,
        path: &'a FreightRoute,
        quantity: Ticks,
        sender: u32,
        deposit: Ticks,
    ) -> Self {
        CapacityRequest::<'a> {
            config,
            map,
            limits,
            path,
            quantity,
            sender,
            deposit,
        }
    }

    fn available(&self, limit: Ref<Limit>) -> Ticks {
        self.limits.at(limit).available()
    }

    fn funded(&self, control: &mut [u32]) -> bool {
        !lt(
            self.available(purse(self.sender)),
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
        if state == FreightFit::TRACKING {
            record = walk.next_region(self.map);
        }
        while record < self.map.regions.count() && state == FreightFit::TRACKING {
            let stock = self.available(track(self.config, record));
            state = select(
                lt(stock, self.quantity),
                FreightFit::DENIED,
                select(
                    lt(stock, upper),
                    FreightFit::EXHAUSTIVE,
                    FreightFit::TRACKING,
                ),
            );
            record = walk.next_region(self.map);
        }
        state
    }

    pub fn fits_tracked(&self, control: &mut [u32]) -> bool {
        let funded = self.funded(control);
        let upper = times(self.quantity, self.map.terms.stations).record(control);
        let mut state = select(
            funded,
            select(
                self.quantity.extract(HIGH_WORD) == 0,
                FreightFit::TRACKING,
                FreightFit::EXHAUSTIVE,
            ),
            FreightFit::DENIED,
        );
        let mut records = Array::<u32>::new(comptime!(TRACKED_REGIONS as usize));
        let mut counts = Array::<u32>::new(comptime!(TRACKED_REGIONS as usize));
        let mut tracked = 0u32;
        let mut walk = RouteWalk::new(self.path);
        let mut record = u32::new(comptime!(i64::from(u32::MAX)));
        if state == FreightFit::TRACKING {
            record = walk.next_region(self.map);
        }
        while record < self.map.regions.count() && state == FreightFit::TRACKING {
            let mut slot = tracked;
            for index in 0..tracked {
                if records[index as usize] == record {
                    slot = index;
                }
            }
            state = select(
                slot < TRACKED_REGIONS,
                FreightFit::TRACKING,
                FreightFit::EXHAUSTIVE,
            );
            if state == FreightFit::TRACKING {
                if slot == tracked {
                    records[slot as usize] = record;
                    counts[slot as usize] = 0;
                    tracked += 1;
                }
                counts[slot as usize] += 1;
                let required = times(self.quantity, counts[slot as usize]).record(control);
                let stock = self.available(track(self.config, record));
                state = select(
                    lt(stock, upper) && lt(stock, required),
                    FreightFit::DENIED,
                    FreightFit::TRACKING,
                );
                record = walk.next_region(self.map);
            }
        }
        let mut allowed = state == FreightFit::TRACKING;
        if state == FreightFit::EXHAUSTIVE {
            allowed = self.fits_exhaustive(control);
        }
        allowed
    }

    pub fn fits(&self, control: &mut [u32]) -> bool {
        let nodes = self.map.terms.stations;
        let mut state = code_word::<FreightFit>(FreightFit::Exhaustive);
        if self.quantity.extract(HIGH_WORD) == 0
            && self.path.railed()
            && self.path.origin < nodes
            && self.path.destination < nodes
        {
            let funded = self.funded(control);
            let original_upper = times(self.quantity, nodes).record(control);
            let visits = route_to(
                &self.map.routes,
                &self.map.terms,
                self.path.stop,
                self.path.destination,
            )
            .visits();
            let upper = minimum(original_upper, times(self.quantity, visits).record(control));
            state = self.walk_regions(
                select(
                    funded,
                    select(visits > 0, FreightFit::TRACKING, FreightFit::EXHAUSTIVE),
                    FreightFit::DENIED,
                ),
                upper,
            );
        }
        let mut allowed = state == FreightFit::TRACKING;
        if state == FreightFit::EXHAUSTIVE {
            allowed = self.fits_tracked(control);
        }
        allowed
    }

    pub fn fits_exhaustive(&self, control: &mut [u32]) -> bool {
        let mut allowed = self.funded(control);
        let mut walk = RouteWalk::new(self.path);
        let mut record = walk.next_region(self.map);
        let upper = times(self.quantity, self.map.terms.stations).record(control);
        while record < self.map.regions.count() && allowed {
            let stock = self.available(track(self.config, record));
            if lt(stock, upper) {
                let required =
                    times(self.quantity, self.path.visits(self.map, record)).record(control);
                allowed = !lt(stock, required);
            }
            record = walk.next_region(self.map);
        }
        allowed
    }
}
