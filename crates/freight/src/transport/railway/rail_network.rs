use super::operations::MaterialPlan;
use super::*;
use bad_econ_compute::storage::tiles::Words;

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
pub(super) fn mark_dirty_carriers(
    network: &mut RailNetwork,
    levels: &LedgerColumn,
    members: &Members,
) {
    let companies = network.company_count;
    let cache = RouteCacheWords::new(companies);
    let carrier = members.group;
    let mut affected = Code::<RouteCacheState>::load(network.companies.get(cache.routes()))
        .is(RouteCacheState::Unknown);
    let mut owner = members.unit;
    while owner < companies && !affected {
        let firm = self::company(&*network, owner, CompanyRecord::FIRM);
        let operating = levels.number(firm);
        let cached = network.companies.get(cache.operating(owner));
        affected = cached != operating && self::shares_track(&*network, carrier, owner);
        owner += members.width;
    }
    let changed = parallel::reduce::<u32>(
        u32::cast_from(affected),
        comptime!(Reduction::Maximum),
        members,
    );
    if members.unit == 0 && carrier < companies {
        network.companies.set(
            cache.carrier(carrier),
            select(
                changed > 0,
                code_word::<RouteCacheState>(RouteCacheState::Dirty),
                code_word::<RouteCacheState>(RouteCacheState::Clean),
            ),
        );
    }
}

#[cube]
pub(super) fn prepare_routes(network: &mut RailNetwork, levels: &LedgerColumn, members: &Members) {
    let companies = network.company_count;
    let cache = RouteCacheWords::new(companies);
    let mut changed = 0u32;
    let mut owner = members.unit;
    while owner < companies {
        let firm = self::company(&*network, owner, CompanyRecord::FIRM);
        network
            .companies
            .set(cache.operating(owner), levels.number(firm));
        changed |= u32::cast_from(
            Code::<RouteCacheState>::load(network.companies.get(cache.carrier(owner)))
                .is(RouteCacheState::Dirty),
        );
        owner += members.width;
    }
    let any = parallel::reduce::<u32>(changed, comptime!(Reduction::Maximum), members);
    if members.unit == 0 {
        network.companies.set(
            cache.routes(),
            select(
                any > 0,
                code_word::<RouteCacheState>(RouteCacheState::Dirty),
                code_word::<RouteCacheState>(RouteCacheState::Clean),
            ),
        );
        if any > 0 {
            network.companies.set(
                cache.quotes(),
                code_word::<RouteCacheState>(RouteCacheState::Dirty),
            );
        }
    }
}

#[cube]
pub(super) fn complete_quotes(network: &mut RailNetwork, members: &Members) {
    if members.item == 0 {
        let cache = RouteCacheWords::new(network.company_count);
        network.companies.set(
            cache.quotes(),
            code_word::<RouteCacheState>(RouteCacheState::Clean),
        );
    }
}

#[cube]
pub(super) fn quotes_stale(network: &RailNetwork) -> bool {
    let cache = RouteCacheWords::new(network.company_count);
    network.companies.get(cache.quotes()) != code_word::<RouteCacheState>(RouteCacheState::Clean)
}

#[cube]
fn route_pair(network: &RailNetwork, invocation: u32) -> u32 {
    let mut pair = invocation;
    match comptime!(network.indexing) {
        RouteStorage::Indexed => {
            if invocation < network.route_rows {
                pair = self::indexed_pair(network, invocation);
            }
        }
        RouteStorage::Dense => (),
    }
    pair
}

#[cube]
fn carrier_dirty(network: &RailNetwork, carrier: u32) -> bool {
    let cache = RouteCacheWords::new(network.company_count);
    let cached_carrier = min(carrier, network.company_count - 1);
    Code::<RouteCacheState>::load(network.companies.get(cache.carrier(cached_carrier)))
        .is(RouteCacheState::Dirty)
}

#[cube]
fn reset_route(network: &mut RailNetwork, route: &RouteRow, node: u32) {
    let origin = route.origin;
    let cell = row_cell(route.row, node);
    network.routes.set(
        cell + RouteCell::DISTANCE as u32,
        select(node == origin, 0, UNREACHABLE),
    );
    network.routes.set(cell + RouteCell::EDGE as u32, u32::MAX);
    network.routes.set(cell + RouteCell::CARRIER as u32, ROAD);
    network.routes.set(cell + RouteCell::FEE as u32, 0);
    network.routes.set(cell + RouteCell::VISITS as u32, 0);
    network.routes.set(
        cell + RouteCell::FOREIGN as u32,
        select(node == origin, 0, UNREACHABLE),
    );
}

#[cube]
fn settle_route(network: &mut RailNetwork, row: u32, node: u32) {
    network
        .routes
        .set(row_cell(row, node) + RouteCell::SETTLED as u32, 1);
}

#[cube]
fn relax_route(
    network: &mut RailNetwork,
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
    let owner = self::segment(&*network, edge, SegmentRecord::OWNER);
    let firm = self::company(&*network, owner, CompanyRecord::FIRM);
    let operating = levels.number(firm);
    let connected = self::shares_track(&*network, carrier, owner)
        && (from == nearest.node || to == nearest.node)
        && self::segment(&*network, edge, SegmentRecord::ORDINAL) < operating
        && (nearest.node != origin || owner == carrier);
    let target = select(from == nearest.node, to, from);
    let destination = row_cell(row, target);
    let distance = nearest.distance + self::segment(&*network, edge, SegmentRecord::LENGTH);
    let foreign_owner = self::foreign_owner(&*network, owner, carrier);
    let foreign = nearest.foreign
        + select(
            foreign_owner,
            self::segment(&*network, edge, SegmentRecord::LENGTH),
            0,
        );
    let improve = connected
        && (foreign < network.routes.get(destination + RouteCell::FOREIGN as u32)
            || foreign == network.routes.get(destination + RouteCell::FOREIGN as u32)
                && distance < network.routes.get(destination + RouteCell::DISTANCE as u32));
    if improve {
        network
            .routes
            .set(destination + RouteCell::DISTANCE as u32, distance);
        network
            .routes
            .set(destination + RouteCell::EDGE as u32, edge);
        network
            .routes
            .set(destination + RouteCell::CARRIER as u32, carrier);
        network
            .routes
            .set(destination + RouteCell::FOREIGN as u32, foreign);
    }
}

#[cube]
fn finish_route(network: &mut RailNetwork, route: &RouteRow, node: u32) {
    let cell = row_cell(route.row, node);
    if network.routes.get(cell + RouteCell::CARRIER as u32) < network.company_count {
        let traversal = FreightRoute {
            days: 0,
            fee: 0,
            origin: route.origin,
            destination: node,
            carrier: route.carrier,
            foreign_distance: 0,
        }
        .traverse(&*network);
        network
            .routes
            .set(cell + RouteCell::FEE as u32, traversal.fee);
        network.routes.set(
            cell + RouteCell::VISITS as u32,
            max(min(traversal.visits, max(traversal.segments, 1)), 1),
        );
    }
}

#[cube]
pub(super) fn rebuild_routes(network: &mut RailNetwork, levels: &LedgerColumn, members: &Members) {
    let invocation = members.item;
    let nodes = network.nodes;
    let pair = self::route_pair(&*network, invocation);
    let carrier = pair / max(nodes, 1);
    let dirty = self::carrier_dirty(&*network, carrier);
    if invocation < network.route_rows && dirty {
        let route = RouteRow {
            row: invocation * nodes * RouteCell::WORDS as u32,
            carrier,
            origin: pair % nodes,
        };
        let row = route.row;
        let incidence = self::incidence(&*network);
        for node in 0..nodes {
            self::reset_route(network, &route, node);
        }
        let mut remaining = u32::cast_from(nodes);
        while remaining > 0 {
            let mut nearest = RouteCandidate::none(nodes);
            for node in 0..nodes {
                nearest.consider(&network.routes, row_cell(row, node), node);
            }
            remaining = select(nearest.node < nodes, remaining - 1, 0);
            if nearest.node < nodes {
                self::settle_route(network, row, nearest.node);
                let incident = self::incident_segments(&*network, incidence, nearest.node);
                for entry in incident.start..incident.end {
                    let edge = self::table_entry(&*network, entry);
                    let from = self::segment(&*network, edge, SegmentRecord::FROM);
                    let to = self::segment(&*network, edge, SegmentRecord::TO);
                    self::relax_route(network, levels, &route, &nearest, edge, from, to);
                }
            }
        }
        for node in 0..nodes {
            self::finish_route(network, &route, node);
        }
    }
}

#[cube]
pub(super) fn rebuild_routes_plane(
    network: &mut RailNetwork,
    levels: &LedgerColumn,
    members: &Members,
) {
    let invocation = members.item / comptime!(ROUTE_PLANE);
    let lane = UNIT_POS_PLANE;
    let nodes = network.nodes;
    let pair = self::route_pair(&*network, invocation);
    let carrier = pair / max(nodes, 1);
    let dirty = self::carrier_dirty(&*network, carrier);
    if invocation < network.route_rows && dirty {
        let route = RouteRow {
            row: invocation * nodes * RouteCell::WORDS as u32,
            carrier,
            origin: pair % nodes,
        };
        let row = route.row;
        let incidence = self::incidence(&*network);
        let mut owned = lane;
        while owned < nodes {
            self::reset_route(network, &route, owned);
            owned += comptime!(ROUTE_PLANE);
        }
        let mut remaining = u32::cast_from(nodes);
        while remaining > 0 {
            let mut candidate = RouteCandidate::none(nodes);
            let mut node = lane;
            while node < nodes {
                candidate.consider(&network.routes, row_cell(row, node), node);
                node += comptime!(ROUTE_PLANE);
            }
            let nearest = candidate.plane_nearest();
            remaining = select(nearest.node < nodes, remaining - 1, 0);
            if nearest.node < nodes {
                if nearest.node % comptime!(ROUTE_PLANE) == lane {
                    self::settle_route(network, row, nearest.node);
                }
                let incident = self::incident_segments(&*network, incidence, nearest.node);
                for entry in incident.start..incident.end {
                    let edge = self::table_entry(&*network, entry);
                    let from = self::segment(&*network, edge, SegmentRecord::FROM);
                    let to = self::segment(&*network, edge, SegmentRecord::TO);
                    let target = select(from == nearest.node, to, from);
                    if target % comptime!(ROUTE_PLANE) == lane {
                        self::relax_route(network, levels, &route, &nearest, edge, from, to);
                    }
                }
            }
        }
        sync_plane_storage();
        let mut node = lane;
        while node < nodes {
            self::finish_route(network, &route, node);
            node += comptime!(ROUTE_PLANE);
        }
    }
}

#[cube]
pub(super) fn company(network: &RailNetwork, company: u32, #[comptime] word: usize) -> u32 {
    network
        .companies
        .get(company * CompanyRecord::WORDS as u32 + word as u32)
}

#[cube]
pub(super) fn segment(network: &RailNetwork, edge: u32, #[comptime] word: usize) -> u32 {
    network
        .segments
        .get(edge * SegmentRecord::WORDS as u32 + word as u32)
}

#[cube]
pub fn region(network: &RailNetwork, record: u32, #[comptime] word: usize) -> u32 {
    network
        .regions
        .get(record * RegionRecord::WORDS as u32 + word as u32)
}

#[cube]
pub(super) fn track_length(network: &RailNetwork, edge: u32) -> u32 {
    ceildiv(
        self::segment(network, edge, SegmentRecord::LENGTH),
        network.length_unit,
    )
}

#[cube]
pub(super) fn owned_segments(network: &RailNetwork, company: u32) -> TableSpan {
    let index = network.segment_count * SegmentRecord::WORDS as u32 + company;
    TableSpan {
        start: network.segments.get(index),
        end: network.segments.get(index + 1),
    }
}

#[cube]
pub(super) fn owned_regions(network: &RailNetwork, company: u32) -> TableSpan {
    let index = network.region_count * RegionRecord::WORDS as u32 + company;
    TableSpan {
        start: network.regions.get(index),
        end: network.regions.get(index + 1),
    }
}

#[cube]
pub(super) fn segment_region(network: &RailNetwork, entry: u32) -> u32 {
    network.segment_regions.get(entry)
}

#[cube]
pub(super) fn shares_track(network: &RailNetwork, carrier: u32, owner: u32) -> bool {
    network
        .access_rights
        .get(carrier * network.company_count + owner)
        > 0
}

#[cube]
pub(super) fn station_access(network: &RailNetwork, actor: u32, #[comptime] word: usize) -> u32 {
    network
        .access
        .get(actor * StationAccess::WORDS as u32 + word as u32)
}

#[cube]
pub(super) fn foreign_owner(network: &RailNetwork, owner: u32, carrier: u32) -> bool {
    self::company(network, owner, CompanyRecord::FOUNDER)
        != self::company(network, carrier, CompanyRecord::FOUNDER)
}

#[cube]
pub(super) fn station_carriers(network: &RailNetwork, station: u32) -> TableSpan {
    TableSpan {
        start: network.station_companies.get(station),
        end: network.station_companies.get(station + 1),
    }
}

#[cube]
pub(super) fn incidence(network: &RailNetwork) -> u32 {
    network.station_companies.get(network.nodes)
}

#[cube]
pub(super) fn incident_segments(network: &RailNetwork, incidence: u32, station: u32) -> TableSpan {
    TableSpan {
        start: network.station_companies.get(incidence + station),
        end: network.station_companies.get(incidence + station + 1),
    }
}

#[cube]
pub(super) fn table_entry(network: &RailNetwork, entry: u32) -> u32 {
    network.station_companies.get(entry)
}

#[cube]
pub(super) fn indexed_pair(network: &RailNetwork, row: u32) -> u32 {
    network
        .station_companies
        .get(network.route_index + network.nodes * network.company_count + row)
}

#[cube]
pub(super) fn route_row(network: &RailNetwork, carrier: u32, origin: u32) -> u32 {
    let mut row = carrier * network.nodes + origin;
    match comptime!(network.indexing) {
        RouteStorage::Indexed => {
            row = network.station_companies.get(network.route_index + row);
        }
        RouteStorage::Dense => (),
    }
    row
}

#[cube]
pub(super) fn route_cell(
    network: &RailNetwork,
    carrier: u32,
    origin: u32,
    destination: u32,
) -> u32 {
    (self::route_row(network, carrier, origin) * network.nodes + destination)
        * RouteCell::WORDS as u32
}

#[cube]
pub(super) fn route_word(
    network: &RailNetwork,
    carrier: u32,
    origin: u32,
    destination: u32,
    #[comptime] word: usize,
) -> u32 {
    network
        .routes
        .get(self::route_cell(network, carrier, origin, destination) + word as u32)
}

#[cube]
pub(super) fn material_units(
    network: &RailNetwork,
    #[comptime] plan: MaterialPlan,
    index: u32,
) -> u32 {
    network.materials.get(comptime!(plan.offset()) + index)
}

#[cube]
pub(super) fn upgrade_wanted(network: &RailNetwork, level: u32, demand: Ticks) -> bool {
    level > 0 && level < MAX_TRACK_LEVEL && lt(times32(level, network.units_per_level), demand)
}

#[cube]
pub fn has_routes(network: &RailNetwork) -> bool {
    comptime!(network.service == RailService::Operating) && network.route_nodes > 0
}

#[cube]
pub fn nearest_station(network: &RailNetwork, actors: &ActorTable, actor: u32) -> u32 {
    let mut chosen = 0;
    let mut distance = u32::new(comptime!(i64::from(u32::MAX)));
    for node in 0..network.nodes {
        let trip = self::station_distance(network, actors, actor, node);
        chosen = select(trip < distance, node, chosen);
        distance = min(distance, trip);
    }
    chosen
}

#[cube]
pub(super) fn refresh_access(
    network: &mut RailNetwork,
    actors: &ActorTable,
    actor_count: u32,
    members: &Members,
) {
    let actor = members.item;
    if actor < actor_count && network.nodes > 0 {
        let x = actors.x(actor);
        let y = actors.y(actor);
        let position = network.access.len() / 2 + actor * StationAccess::WORDS as u32;
        if network.access.get(position) != x + 1 || network.access.get(position + 1) != y {
            let node = self::nearest_station(&*network, actors, actor);
            let entry = actor * StationAccess::WORDS as u32;
            network
                .access
                .set(entry + StationAccess::STATION as u32, node);
            network.access.set(
                entry + StationAccess::DISTANCE as u32,
                self::station_distance(&*network, actors, actor, node),
            );
            network.access.set(position, x + 1);
            network.access.set(position + 1, y);
        }
    }
}

#[cube]
pub fn station_distance(network: &RailNetwork, actors: &ActorTable, actor: u32, node: u32) -> u32 {
    let x = actors.x(actor);
    let y = actors.y(actor);
    let nx = network.stations.get(node * 2);
    let ny = network.stations.get(node * 2 + 1);
    max(x, nx) - min(x, nx) + max(y, ny) - min(y, ny)
}

#[cube]
pub(super) fn refresh_inbound(network: &mut RailNetwork, ring: u32, members: &Members) {
    let destination = members.item;
    let nodes = network.nodes;
    if destination < nodes && self::quotes_stale(&*network) {
        let mut origin = 0u32;
        let mut connected = false;
        while origin < nodes && !connected {
            let last = (origin * nodes + destination + 1) * ring - 1;
            connected = network.quotes.get(last) < network.company_count;
            origin += 1;
        }
        network.quotes.set(
            QuoteTable::new(nodes, ring).inbound(destination),
            u32::cast_from(connected),
        );
    }
}

#[cube]
pub(crate) fn serves_buyer(network: &RailNetwork, buyer: u32, ring: u32) -> bool {
    let mut available = false;
    if self::has_routes(network) {
        available = true;
        match comptime!(network.indexing) {
            RouteStorage::Indexed => {
                let node = self::station_access(network, buyer, StationAccess::STATION);
                available = network
                    .quotes
                    .get(QuoteTable::new(network.nodes, ring).inbound(node))
                    != 0;
            }
            RouteStorage::Dense => (),
        }
    }
    available
}

#[cube]
pub(super) fn refresh_quotes(
    network: &mut RailNetwork,
    ring: u32,
    shipment_speed: u32,
    members: &Members,
) {
    let index = members.item;
    let nodes = network.nodes;
    let dirty = self::quotes_stale(&*network);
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
        let carriers = self::station_carriers(&*network, selected.origin);
        for entry in carriers.start..carriers.end {
            let company = self::table_entry(&*network, entry);
            let base = self::route_cell(&*network, company, selected.origin, selected.destination);
            let path = FreightRoute {
                days: travel_days(
                    network.routes.get(base + RouteCell::DISTANCE as u32),
                    shipment_speed * network.speed_multiplier,
                ),
                fee: network.routes.get(base + RouteCell::FEE as u32),
                origin: selected.origin,
                destination: selected.destination,
                carrier: network.routes.get(base + RouteCell::CARRIER as u32),
                foreign_distance: network.routes.get(base + RouteCell::FOREIGN as u32),
            };
            if path.carrier < network.company_count
                && path.days <= limit
                && path.preferred_to(&selected)
            {
                selected.replace(&path);
            }
        }
        let table = QuoteTable::new(nodes, ring);
        network.quotes.set(index, selected.carrier);
        network.quotes.set(table.days(index), selected.days);
        network.quotes.set(table.fee(index), selected.fee);
        network
            .quotes
            .set(table.foreign(index), selected.foreign_distance);
    }
}

#[cube]
pub(super) fn access_fare(network: &RailNetwork, owner: u32, carrier: u32, regions: u32) -> u32 {
    let mut fee = 0;
    if owner < network.company_count {
        let foreign = self::foreign_owner(network, owner, carrier);
        let units = select(foreign, regions, 0);
        fee = units * self::company(network, owner, CompanyRecord::ACCESS_FEE);
    }
    fee
}
