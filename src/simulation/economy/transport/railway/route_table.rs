use super::*;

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
