use super::operations::MaterialPlan;
use super::*;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_core::table::Ref;

#[derive(CubeType, Clone, Copy)]
pub(super) struct RouteRow {
    row: u32,
    carrier: u32,
    origin: u32,
}

#[cube]
impl RouteRow {
    pub(super) fn of(network: &RailNetwork, route: u32) -> RouteRow {
        let nodes = network.nodes;
        let pair = self::route_pair(network, route);
        RouteRow {
            row: route * nodes * RouteCell::WORDS as u32,
            carrier: pair / nodes,
            origin: pair % nodes,
        }
    }

    pub(super) fn dirty(&self, carriers: &Carriers) -> bool {
        carriers
            .at(Ref::<Carrier>::new(self.carrier))
            .routes()
            .is(RouteCacheState::Dirty)
    }

    pub(super) fn draw(&self, network: &mut RailNetwork, levels: &LedgerColumn, group: &Group) {
        let nodes = network.nodes;
        let incidence = self::incidence(&*network);
        for node in group.split(0u32, nodes) {
            self.reset(network, node);
        }
        let mut remaining = u32::cast_from(nodes);
        while remaining > 0 {
            let nearest = self.nearest(&*network, group);
            remaining = select(nearest.node < nodes, remaining - 1, 0);
            if nearest.node < nodes {
                if nearest.node % group.width() == group.lane() {
                    self.settle(network, nearest.node);
                }
                let incident = self::incident_segments(&*network, incidence, nearest.node);
                for entry in incident.start..incident.end {
                    let edge = self::table_entry(&*network, entry);
                    let from = self::segment(&*network, edge, SegmentRecord::FROM);
                    let to = self::segment(&*network, edge, SegmentRecord::TO);
                    let target = select(from == nearest.node, to, from);
                    if target % group.width() == group.lane() {
                        self.relax(network, levels, &nearest, edge, from, to);
                    }
                }
            }
        }
    }

    pub(super) fn price(&self, network: &mut RailNetwork, group: &Group) {
        for node in group.split(0u32, network.nodes) {
            self.finish(network, node);
        }
    }

    fn cell(&self, node: u32) -> u32 {
        self.row + node * RouteCell::WORDS as u32
    }

    fn nearest(&self, network: &RailNetwork, group: &Group) -> RouteCandidate {
        let mut candidate = RouteCandidate::none(network.nodes);
        for node in group.split(0u32, network.nodes) {
            candidate.consider(&network.routes, self.cell(node), node);
        }
        candidate.across(group)
    }

    fn reset(&self, network: &mut RailNetwork, node: u32) {
        let cell = self.cell(node);
        let distance = select(node == self.origin, 0, UNREACHABLE);
        network
            .routes
            .set(cell + RouteCell::DISTANCE as u32, distance);
        network.routes.set(cell + RouteCell::EDGE as u32, u32::MAX);
        network.routes.set(cell + RouteCell::CARRIER as u32, ROAD);
        network.routes.set(cell + RouteCell::FEE as u32, 0);
        network.routes.set(cell + RouteCell::VISITS as u32, 0);
        network
            .routes
            .set(cell + RouteCell::FOREIGN as u32, distance);
    }

    fn settle(&self, network: &mut RailNetwork, node: u32) {
        network
            .routes
            .set(self.cell(node) + RouteCell::SETTLED as u32, 1);
    }

    fn relax(
        &self,
        network: &mut RailNetwork,
        levels: &LedgerColumn,
        nearest: &RouteCandidate,
        edge: u32,
        from: u32,
        to: u32,
    ) {
        let carrier = self.carrier;
        let owner = self::segment(&*network, edge, SegmentRecord::OWNER);
        let firm = self::company(&*network, owner, CompanyRecord::FIRM);
        let operating = levels.number(firm);
        let connected = self::shares_track(&*network, carrier, owner)
            && (from == nearest.node || to == nearest.node)
            && self::segment(&*network, edge, SegmentRecord::ORDINAL) < operating
            && (nearest.node != self.origin || owner == carrier);
        let destination = self.cell(select(from == nearest.node, to, from));
        let length = self::segment(&*network, edge, SegmentRecord::LENGTH);
        let distance = nearest.distance + length;
        let foreign =
            nearest.foreign + select(self::foreign_owner(&*network, owner, carrier), length, 0);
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

    fn finish(&self, network: &mut RailNetwork, node: u32) {
        let cell = self.cell(node);
        if network.routes.get(cell + RouteCell::CARRIER as u32) < network.company_count {
            let traversal = FreightRoute {
                days: 0,
                fee: 0,
                origin: self.origin,
                destination: node,
                carrier: self.carrier,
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

    fn across(&self, group: &Group) -> RouteCandidate {
        let foreign = group.minimum(self.foreign);
        let distance = group.minimum(select(self.foreign == foreign, self.distance, u32::MAX));
        let node = group.minimum(select(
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
pub(super) fn track_changed(
    network: &RailNetwork,
    levels: &LedgerColumn,
    carriers: &Carriers,
    carrier: u32,
    group: &Group,
) -> bool {
    let mut changed = carriers
        .at(Ref::<Carrier>::new(carrier))
        .routes()
        .is(RouteCacheState::Unknown);
    for owner in group.split(0u32, carriers.count()) {
        let track = carriers.at(Ref::<Carrier>::new(owner));
        changed = changed
            || track.operating() != levels.number(track.firm().row())
                && self::shares_track(network, carrier, owner);
    }
    group.maximum(u32::cast_from(changed)) > 0
}

#[cube]
fn route_pair(network: &RailNetwork, route: u32) -> u32 {
    match comptime!(network.indexing) {
        RouteStorage::Indexed => self::indexed_pair(network, route),
        RouteStorage::Dense => route,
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
pub(super) fn refresh_access(network: &mut RailNetwork, actors: &ActorTable, actor: u32) {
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

#[cube]
pub fn station_distance(network: &RailNetwork, actors: &ActorTable, actor: u32, node: u32) -> u32 {
    let x = actors.x(actor);
    let y = actors.y(actor);
    let nx = network.stations.get(node * 2);
    let ny = network.stations.get(node * 2 + 1);
    max(x, nx) - min(x, nx) + max(y, ny) - min(y, ny)
}

#[cube]
fn requoted(network: &RailNetwork, carriers: &Carriers, served: &TableSpan) -> bool {
    let mut stale = false;
    for entry in served.start..served.end {
        let company = self::table_entry(network, entry);
        stale = stale
            || carriers
                .at(Ref::<Carrier>::new(company))
                .quotes()
                .is_not(RouteCacheState::Clean);
    }
    stale
}

#[cube]
pub(super) fn refresh_quotes(
    network: &mut RailNetwork,
    carriers: &Carriers,
    ring: u32,
    shipment_speed: u32,
    quote: u32,
) {
    let nodes = network.nodes;
    let limit = quote % ring;
    let pair = quote / ring;
    let mut selected = FreightRoute {
        days: u32::MAX,
        fee: u32::MAX,
        origin: pair / nodes,
        destination: pair % nodes,
        carrier: ROAD,
        foreign_distance: u32::MAX,
    };
    let served = self::station_carriers(&*network, selected.origin);
    if self::requoted(&*network, carriers, &served) {
        for entry in served.start..served.end {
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
        network.quotes.set(quote, selected.carrier);
        network.quotes.set(table.days(quote), selected.days);
        network.quotes.set(table.fee(quote), selected.fee);
        network
            .quotes
            .set(table.foreign(quote), selected.foreign_distance);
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
