use super::operations::MaterialPlan;
use super::*;
use crate::simulation::storage::tiles::Words;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum RailService {
    Absent,
    Operating,
}

#[derive(CubeType, CubeLaunch)]
pub struct RailNetwork {
    #[cube(comptime)]
    pub service: RailService,
    #[cube(comptime)]
    pub indexing: RouteStorage,
    pub route_nodes: u32,
    pub nodes: u32,
    pub route_index: u32,
    pub route_rows: u32,
    pub company_count: u32,
    pub segment_count: u32,
    pub speed_multiplier: u32,
    pub length_unit: u32,
    pub stations: Words,
    pub access: Words,
    pub companies: Words,
    pub station_companies: Words,
    pub access_rights: Words,
    pub segments: Words,
    pub materials: Words,
    pub routes: Words,
    pub quotes: Words,
    pub regions: Words,
    pub segment_regions: Words,
    pub region_count: u32,
    pub region_base: u32,
    pub region_blocks: u32,
    pub initial_actors: u32,
    pub units_per_level: u32,
}

#[cube]
fn row_cell(row: u32, node: u32) -> u32 {
    row + node * RouteCell::WORDS as u32
}

#[derive(CubeType, Clone, Copy)]
struct RouteRow {
    row: u32,
    carrier: u32,
    origin: u32,
}

#[derive(CubeType, Clone, Copy)]
struct RouteCandidate {
    node: u32,
    distance: u32,
    foreign: u32,
}

#[cube]
impl RouteCandidate {
    fn none(nodes: u32) -> RouteCandidate {
        RouteCandidate {
            node: u32::cast_from(nodes),
            distance: u32::new(comptime!(i64::from(UNREACHABLE))),
            foreign: u32::new(comptime!(i64::from(UNREACHABLE))),
        }
    }

    fn consider(&mut self, routes: &Words, cell: u32, node: u32) {
        let foreign = routes.get(cell + RouteCell::FOREIGN as u32);
        let distance = routes.get(cell + RouteCell::DISTANCE as u32);
        let improve = routes.get(cell + RouteCell::SETTLED as u32) == 0
            && (foreign < self.foreign || foreign == self.foreign && distance < self.distance);
        self.node = select(improve, node, self.node);
        self.distance = select(improve, distance, self.distance);
        self.foreign = select(improve, foreign, self.foreign);
    }

    fn plane_nearest(&self) -> RouteCandidate {
        let foreign = plane_min(self.foreign);
        let distance = plane_min(select(self.foreign == foreign, self.distance, u32::MAX));
        let node = plane_min(select(
            self.foreign == foreign && self.distance == distance,
            self.node,
            u32::MAX,
        ));
        RouteCandidate {
            node,
            distance,
            foreign,
        }
    }
}

#[cube]
impl RailNetwork {
    pub(super) fn mark_dirty_carriers(&mut self, levels: &LedgerColumn, members: &Members) {
        let companies = self.company_count;
        let cache = RouteCacheWords::new(companies);
        let carrier = members.group;
        let mut affected = Code::<RouteCacheState>::load(self.companies.get(cache.routes()))
            .is(RouteCacheState::Unknown);
        let mut owner = members.unit;
        while owner < companies && !affected {
            let firm = self.company(owner, CompanyRecord::FIRM);
            let operating = levels.number(firm);
            let cached = self.companies.get(cache.operating(owner));
            affected = cached != operating && self.shares_track(carrier, owner);
            owner += members.width;
        }
        let changed = parallel::reduce::<u32>(
            u32::cast_from(affected),
            comptime!(Reduction::Maximum),
            members,
        );
        if members.unit == 0 && carrier < companies {
            self.companies.set(
                cache.carrier(carrier),
                select(
                    changed > 0,
                    code_word::<RouteCacheState>(RouteCacheState::Dirty),
                    code_word::<RouteCacheState>(RouteCacheState::Clean),
                ),
            );
        }
    }

    pub(super) fn prepare_routes(&mut self, levels: &LedgerColumn, members: &Members) {
        let companies = self.company_count;
        let cache = RouteCacheWords::new(companies);
        let mut changed = 0u32;
        let mut owner = members.unit;
        while owner < companies {
            let firm = self.company(owner, CompanyRecord::FIRM);
            self.companies
                .set(cache.operating(owner), levels.number(firm));
            changed |= u32::cast_from(
                Code::<RouteCacheState>::load(self.companies.get(cache.carrier(owner)))
                    .is(RouteCacheState::Dirty),
            );
            owner += members.width;
        }
        let any = parallel::reduce::<u32>(changed, comptime!(Reduction::Maximum), members);
        if members.unit == 0 {
            self.companies.set(
                cache.routes(),
                select(
                    any > 0,
                    code_word::<RouteCacheState>(RouteCacheState::Dirty),
                    code_word::<RouteCacheState>(RouteCacheState::Clean),
                ),
            );
            if any > 0 {
                self.companies.set(
                    cache.quotes(),
                    code_word::<RouteCacheState>(RouteCacheState::Dirty),
                );
            }
        }
    }

    pub(super) fn complete_quotes(&mut self, members: &Members) {
        if members.item == 0 {
            let cache = RouteCacheWords::new(self.company_count);
            self.companies.set(
                cache.quotes(),
                code_word::<RouteCacheState>(RouteCacheState::Clean),
            );
        }
    }

    pub(super) fn quotes_stale(&self) -> bool {
        let cache = RouteCacheWords::new(self.company_count);
        self.companies.get(cache.quotes()) != code_word::<RouteCacheState>(RouteCacheState::Clean)
    }

    fn route_pair(&self, invocation: u32) -> u32 {
        let mut pair = invocation;
        match comptime!(self.indexing) {
            RouteStorage::Indexed => {
                if invocation < self.route_rows {
                    pair = self.indexed_pair(invocation);
                }
            }
            RouteStorage::Dense => (),
        }
        pair
    }

    fn carrier_dirty(&self, carrier: u32) -> bool {
        let cache = RouteCacheWords::new(self.company_count);
        let cached_carrier = min(carrier, self.company_count - 1);
        Code::<RouteCacheState>::load(self.companies.get(cache.carrier(cached_carrier)))
            .is(RouteCacheState::Dirty)
    }

    fn reset_route(&mut self, route: &RouteRow, node: u32) {
        let origin = route.origin;
        let cell = row_cell(route.row, node);
        self.routes.set(
            cell + RouteCell::DISTANCE as u32,
            select(node == origin, 0, UNREACHABLE),
        );
        self.routes.set(cell + RouteCell::EDGE as u32, u32::MAX);
        self.routes.set(cell + RouteCell::CARRIER as u32, ROAD);
        self.routes.set(cell + RouteCell::FEE as u32, 0);
        self.routes.set(cell + RouteCell::VISITS as u32, 0);
        self.routes.set(
            cell + RouteCell::FOREIGN as u32,
            select(node == origin, 0, UNREACHABLE),
        );
    }

    fn settle_route(&mut self, row: u32, node: u32) {
        self.routes
            .set(row_cell(row, node) + RouteCell::SETTLED as u32, 1);
    }

    fn relax_route(
        &mut self,
        levels: &LedgerColumn,
        route: &RouteRow,
        nearest: &RouteCandidate,
        edge: u32,
        from: u32,
        to: u32,
    ) {
        let carrier = route.carrier;
        let origin = route.origin;
        let row = route.row;
        let owner = self.segment(edge, SegmentRecord::OWNER);
        let firm = self.company(owner, CompanyRecord::FIRM);
        let operating = levels.number(firm);
        let connected = self.shares_track(carrier, owner)
            && (from == nearest.node || to == nearest.node)
            && self.segment(edge, SegmentRecord::ORDINAL) < operating
            && (nearest.node != origin || owner == carrier);
        let target = select(from == nearest.node, to, from);
        let destination = row_cell(row, target);
        let distance = nearest.distance + self.segment(edge, SegmentRecord::LENGTH);
        let foreign_owner = self.foreign_owner(owner, carrier);
        let foreign =
            nearest.foreign + select(foreign_owner, self.segment(edge, SegmentRecord::LENGTH), 0);
        let improve = connected
            && (foreign < self.routes.get(destination + RouteCell::FOREIGN as u32)
                || foreign == self.routes.get(destination + RouteCell::FOREIGN as u32)
                    && distance < self.routes.get(destination + RouteCell::DISTANCE as u32));
        if improve {
            self.routes
                .set(destination + RouteCell::DISTANCE as u32, distance);
            self.routes.set(destination + RouteCell::EDGE as u32, edge);
            self.routes
                .set(destination + RouteCell::CARRIER as u32, carrier);
            self.routes
                .set(destination + RouteCell::FOREIGN as u32, foreign);
        }
    }

    fn finish_route(&mut self, route: &RouteRow, node: u32) {
        let cell = row_cell(route.row, node);
        if self.routes.get(cell + RouteCell::CARRIER as u32) < self.company_count {
            let traversal = FreightRoute {
                days: 0,
                fee: 0,
                origin: route.origin,
                destination: node,
                carrier: route.carrier,
                foreign_distance: 0,
            }
            .traverse(&*self);
            self.routes.set(cell + RouteCell::FEE as u32, traversal.fee);
            self.routes.set(
                cell + RouteCell::VISITS as u32,
                max(min(traversal.visits, max(traversal.segments, 1)), 1),
            );
        }
    }

    pub(super) fn rebuild_routes(&mut self, levels: &LedgerColumn, members: &Members) {
        let invocation = members.item;
        let nodes = self.nodes;
        let pair = self.route_pair(invocation);
        let carrier = pair / max(nodes, 1);
        let dirty = self.carrier_dirty(carrier);
        if invocation < self.route_rows && dirty {
            let route = RouteRow {
                row: invocation * nodes * RouteCell::WORDS as u32,
                carrier,
                origin: pair % nodes,
            };
            let row = route.row;
            let incidence = self.incidence();
            for node in 0..nodes {
                self.reset_route(&route, node);
            }
            let mut remaining = u32::cast_from(nodes);
            while remaining > 0 {
                let mut nearest = RouteCandidate::none(nodes);
                for node in 0..nodes {
                    nearest.consider(&self.routes, row_cell(row, node), node);
                }
                remaining = select(nearest.node < nodes, remaining - 1, 0);
                if nearest.node < nodes {
                    self.settle_route(row, nearest.node);
                    let incident = self.incident_segments(incidence, nearest.node);
                    for entry in incident.start..incident.end {
                        let edge = self.table_entry(entry);
                        let from = self.segment(edge, SegmentRecord::FROM);
                        let to = self.segment(edge, SegmentRecord::TO);
                        self.relax_route(levels, &route, &nearest, edge, from, to);
                    }
                }
            }
            for node in 0..nodes {
                self.finish_route(&route, node);
            }
        }
    }

    pub(super) fn rebuild_routes_plane(&mut self, levels: &LedgerColumn, members: &Members) {
        let invocation = members.item / comptime!(ROUTE_PLANE);
        let lane = UNIT_POS_PLANE;
        let nodes = self.nodes;
        let pair = self.route_pair(invocation);
        let carrier = pair / max(nodes, 1);
        let dirty = self.carrier_dirty(carrier);
        if invocation < self.route_rows && dirty {
            let route = RouteRow {
                row: invocation * nodes * RouteCell::WORDS as u32,
                carrier,
                origin: pair % nodes,
            };
            let row = route.row;
            let incidence = self.incidence();
            let mut owned = lane;
            while owned < nodes {
                self.reset_route(&route, owned);
                owned += comptime!(ROUTE_PLANE);
            }
            let mut remaining = u32::cast_from(nodes);
            while remaining > 0 {
                let mut candidate = RouteCandidate::none(nodes);
                let mut node = lane;
                while node < nodes {
                    candidate.consider(&self.routes, row_cell(row, node), node);
                    node += comptime!(ROUTE_PLANE);
                }
                let nearest = candidate.plane_nearest();
                remaining = select(nearest.node < nodes, remaining - 1, 0);
                if nearest.node < nodes {
                    if nearest.node % comptime!(ROUTE_PLANE) == lane {
                        self.settle_route(row, nearest.node);
                    }
                    let incident = self.incident_segments(incidence, nearest.node);
                    for entry in incident.start..incident.end {
                        let edge = self.table_entry(entry);
                        let from = self.segment(edge, SegmentRecord::FROM);
                        let to = self.segment(edge, SegmentRecord::TO);
                        let target = select(from == nearest.node, to, from);
                        if target % comptime!(ROUTE_PLANE) == lane {
                            self.relax_route(levels, &route, &nearest, edge, from, to);
                        }
                    }
                }
            }
            sync_plane_storage();
            let mut node = lane;
            while node < nodes {
                self.finish_route(&route, node);
                node += comptime!(ROUTE_PLANE);
            }
        }
    }
}

#[cube]
impl RailNetwork {
    pub(super) fn company(&self, company: u32, #[comptime] word: usize) -> u32 {
        self.companies
            .get(company * CompanyRecord::WORDS as u32 + word as u32)
    }

    pub(super) fn segment(&self, edge: u32, #[comptime] word: usize) -> u32 {
        self.segments
            .get(edge * SegmentRecord::WORDS as u32 + word as u32)
    }

    pub(super) fn region(&self, record: u32, #[comptime] word: usize) -> u32 {
        self.regions
            .get(record * RegionRecord::WORDS as u32 + word as u32)
    }

    pub(super) fn track_length(&self, edge: u32) -> u32 {
        ceildiv(self.segment(edge, SegmentRecord::LENGTH), self.length_unit)
    }

    pub(super) fn owned_segments(&self, company: u32) -> TableSpan {
        let index = self.segment_count * SegmentRecord::WORDS as u32 + company;
        TableSpan {
            start: self.segments.get(index),
            end: self.segments.get(index + 1),
        }
    }

    pub(super) fn owned_regions(&self, company: u32) -> TableSpan {
        let index = self.region_count * RegionRecord::WORDS as u32 + company;
        TableSpan {
            start: self.regions.get(index),
            end: self.regions.get(index + 1),
        }
    }

    pub(super) fn segment_region(&self, entry: u32) -> u32 {
        self.segment_regions.get(entry)
    }

    pub(super) fn shares_track(&self, carrier: u32, owner: u32) -> bool {
        self.access_rights.get(carrier * self.company_count + owner) > 0
    }

    pub(super) fn station_access(&self, actor: u32, #[comptime] word: usize) -> u32 {
        self.access
            .get(actor * StationAccess::WORDS as u32 + word as u32)
    }

    pub(super) fn foreign_owner(&self, owner: u32, carrier: u32) -> bool {
        self.company(owner, CompanyRecord::FOUNDER) != self.company(carrier, CompanyRecord::FOUNDER)
    }

    pub(super) fn station_carriers(&self, station: u32) -> TableSpan {
        TableSpan {
            start: self.station_companies.get(station),
            end: self.station_companies.get(station + 1),
        }
    }

    pub(super) fn incidence(&self) -> u32 {
        self.station_companies.get(self.nodes)
    }

    pub(super) fn incident_segments(&self, incidence: u32, station: u32) -> TableSpan {
        TableSpan {
            start: self.station_companies.get(incidence + station),
            end: self.station_companies.get(incidence + station + 1),
        }
    }

    pub(super) fn table_entry(&self, entry: u32) -> u32 {
        self.station_companies.get(entry)
    }

    pub(super) fn indexed_pair(&self, row: u32) -> u32 {
        self.station_companies
            .get(self.route_index + self.nodes * self.company_count + row)
    }

    pub(super) fn route_row(&self, carrier: u32, origin: u32) -> u32 {
        let mut row = carrier * self.nodes + origin;
        match comptime!(self.indexing) {
            RouteStorage::Indexed => {
                row = self.station_companies.get(self.route_index + row);
            }
            RouteStorage::Dense => (),
        }
        row
    }

    pub(super) fn route_cell(&self, carrier: u32, origin: u32, destination: u32) -> u32 {
        (self.route_row(carrier, origin) * self.nodes + destination) * RouteCell::WORDS as u32
    }

    pub(super) fn route_word(
        &self,
        carrier: u32,
        origin: u32,
        destination: u32,
        #[comptime] word: usize,
    ) -> u32 {
        self.routes
            .get(self.route_cell(carrier, origin, destination) + word as u32)
    }
}

#[cube]
impl RailNetwork {
    pub(super) fn material_units(&self, #[comptime] plan: MaterialPlan, index: u32) -> u32 {
        self.materials.get(comptime!(plan.offset()) + index)
    }

    pub(super) fn upgrade_wanted(&self, level: u32, demand: Ticks) -> bool {
        level > 0 && level < MAX_TRACK_LEVEL && lt(times32(level, self.units_per_level), demand)
    }
}

#[cube]
impl RailNetwork {
    pub(crate) fn has_routes(&self) -> bool {
        comptime!(self.service == RailService::Operating) && self.route_nodes > 0
    }

    pub(super) fn nearest_station(&self, actors: &ActorTable, actor: u32) -> u32 {
        let mut chosen = 0;
        let mut distance = u32::new(comptime!(i64::from(u32::MAX)));
        for node in 0..self.nodes {
            let trip = self.station_distance(actors, actor, node);
            chosen = select(trip < distance, node, chosen);
            distance = min(distance, trip);
        }
        chosen
    }

    pub(super) fn refresh_access(
        &mut self,
        actors: &ActorTable,
        actor_count: u32,
        members: &Members,
    ) {
        let actor = members.item;
        if actor < actor_count && self.nodes > 0 {
            let x = actors.x(actor);
            let y = actors.y(actor);
            let position = self.access.len() / 2 + actor * StationAccess::WORDS as u32;
            if self.access.get(position) != x + 1 || self.access.get(position + 1) != y {
                let node = self.nearest_station(actors, actor);
                let entry = actor * StationAccess::WORDS as u32;
                self.access.set(entry + StationAccess::STATION as u32, node);
                self.access.set(
                    entry + StationAccess::DISTANCE as u32,
                    self.station_distance(actors, actor, node),
                );
                self.access.set(position, x + 1);
                self.access.set(position + 1, y);
            }
        }
    }

    pub(super) fn station_distance(&self, actors: &ActorTable, actor: u32, node: u32) -> u32 {
        let x = actors.x(actor);
        let y = actors.y(actor);
        let nx = self.stations.get(node * 2);
        let ny = self.stations.get(node * 2 + 1);
        max(x, nx) - min(x, nx) + max(y, ny) - min(y, ny)
    }

    pub(super) fn refresh_inbound(&mut self, ring: u32, members: &Members) {
        let destination = members.item;
        let nodes = self.nodes;
        if destination < nodes && self.quotes_stale() {
            let mut origin = 0u32;
            let mut connected = false;
            while origin < nodes && !connected {
                let last = (origin * nodes + destination + 1) * ring - 1;
                connected = self.quotes.get(last) < self.company_count;
                origin += 1;
            }
            self.quotes.set(
                QuoteTable::new(nodes, ring).inbound(destination),
                u32::cast_from(connected),
            );
        }
    }

    pub(crate) fn serves_buyer(&self, buyer: u32, ring: u32) -> bool {
        let mut available = false;
        if self.has_routes() {
            available = true;
            match comptime!(self.indexing) {
                RouteStorage::Indexed => {
                    let node = self.station_access(buyer, StationAccess::STATION);
                    available = self
                        .quotes
                        .get(QuoteTable::new(self.nodes, ring).inbound(node))
                        != 0;
                }
                RouteStorage::Dense => (),
            }
        }
        available
    }

    pub(super) fn refresh_quotes(&mut self, ring: u32, shipment_speed: u32, members: &Members) {
        let index = members.item;
        let nodes = self.nodes;
        let dirty = self.quotes_stale();
        if index < nodes * nodes * ring && dirty {
            let limit = index % ring;
            let pair = index / ring;
            let mut selected = FreightRoute {
                days: u32::MAX,
                fee: u32::MAX,
                origin: pair / nodes,
                destination: pair % nodes,
                carrier: ROAD,
                foreign_distance: u32::MAX,
            };
            let carriers = self.station_carriers(selected.origin);
            for entry in carriers.start..carriers.end {
                let company = self.table_entry(entry);
                let base = self.route_cell(company, selected.origin, selected.destination);
                let path = FreightRoute {
                    days: travel_days(
                        self.routes.get(base + RouteCell::DISTANCE as u32),
                        shipment_speed * self.speed_multiplier,
                    ),
                    fee: self.routes.get(base + RouteCell::FEE as u32),
                    origin: selected.origin,
                    destination: selected.destination,
                    carrier: self.routes.get(base + RouteCell::CARRIER as u32),
                    foreign_distance: self.routes.get(base + RouteCell::FOREIGN as u32),
                };
                if path.carrier < self.company_count
                    && path.days <= limit
                    && path.preferred_to(&selected)
                {
                    selected.replace(&path);
                }
            }
            let table = QuoteTable::new(nodes, ring);
            self.quotes.set(index, selected.carrier);
            self.quotes.set(table.days(index), selected.days);
            self.quotes.set(table.fee(index), selected.fee);
            self.quotes
                .set(table.foreign(index), selected.foreign_distance);
        }
    }

    pub(super) fn access_fare(&self, owner: u32, carrier: u32, regions: u32) -> u32 {
        let mut fee = 0;
        if owner < self.company_count {
            let foreign = self.foreign_owner(owner, carrier);
            let units = select(foreign, regions, 0);
            fee = units * self.company(owner, CompanyRecord::ACCESS_FEE);
        }
        fee
    }
}
