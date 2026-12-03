use super::*;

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

    fn consider(&mut self, routes: &[u32], cell: usize, node: u32) {
        let foreign = routes[cell + RouteCell::FOREIGN];
        let distance = routes[cell + RouteCell::DISTANCE];
        let improve = routes[cell + RouteCell::SETTLED] == 0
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
    pub(super) fn mark_dirty_carriers(&mut self, levels: &LedgerColumn<'_>) {
        let companies = self.company_count;
        let cache = RouteCacheWords::new(companies);
        let carrier = CUBE_POS as u32;
        let mut affected = Code::<RouteCacheState>::load(self.companies[cache.routes()])
            .is(RouteCacheState::Unknown);
        let mut owner = UNIT_POS;
        while owner < companies && !affected {
            let firm = self.company(owner, CompanyRecord::FIRM);
            let operating = levels.number(firm);
            let cached = self.companies[cache.operating(owner)];
            affected = cached != operating
                && self.access_rights[(carrier * companies + owner) as usize] > 0;
            owner += CUBE_DIM;
        }
        let changed =
            parallel::reduce::<u32>(u32::cast_from(affected), comptime!(Reduction::Maximum));
        if UNIT_POS == 0 && carrier < companies {
            self.companies[cache.carrier(carrier)] = select(
                changed > 0,
                code_word::<RouteCacheState>(RouteCacheState::Dirty),
                code_word::<RouteCacheState>(RouteCacheState::Clean),
            );
        }
    }

    pub(super) fn prepare_routes(&mut self, levels: &LedgerColumn<'_>) {
        let companies = self.company_count;
        let cache = RouteCacheWords::new(companies);
        let mut changed = 0u32;
        let mut owner = UNIT_POS;
        while owner < companies {
            let firm = self.company(owner, CompanyRecord::FIRM);
            self.companies[cache.operating(owner)] = levels.number(firm);
            changed |= u32::cast_from(
                Code::<RouteCacheState>::load(self.companies[cache.carrier(owner)])
                    .is(RouteCacheState::Dirty),
            );
            owner += CUBE_DIM;
        }
        let any = parallel::reduce::<u32>(changed, comptime!(Reduction::Maximum));
        if UNIT_POS == 0 {
            self.companies[cache.routes()] = select(
                any > 0,
                code_word::<RouteCacheState>(RouteCacheState::Dirty),
                code_word::<RouteCacheState>(RouteCacheState::Clean),
            );
            if any > 0 {
                self.companies[cache.quotes()] =
                    code_word::<RouteCacheState>(RouteCacheState::Dirty);
            }
        }
    }

    pub(super) fn complete_quotes(&mut self) {
        if ABSOLUTE_POS == 0 {
            let cache = RouteCacheWords::new(self.company_count);
            self.companies[cache.quotes()] = code_word::<RouteCacheState>(RouteCacheState::Clean);
        }
    }

    pub(super) fn quotes_stale(&self) -> bool {
        let cache = RouteCacheWords::new(self.company_count);
        self.companies[cache.quotes()] != code_word::<RouteCacheState>(RouteCacheState::Clean)
    }

    fn route_pair(&self, invocation: u32) -> u32 {
        let mut pair = invocation;
        match comptime!(self.indexing) {
            RouteIndexing::Indexed => {
                if invocation < self.route_rows {
                    pair = self.station_companies[(self.route_index
                        + self.nodes * self.company_count
                        + invocation) as usize];
                }
            }
            RouteIndexing::Dense => (),
        }
        pair
    }

    fn carrier_dirty(&self, carrier: u32) -> bool {
        let cache = RouteCacheWords::new(self.company_count);
        let cached_carrier = min(carrier, self.company_count - 1);
        Code::<RouteCacheState>::load(self.companies[cache.carrier(cached_carrier)])
            .is(RouteCacheState::Dirty)
    }

    fn reset_route(&mut self, row: u32, node: u32, origin: u32) {
        let cell = (row + node * RouteCell::WORDS as u32) as usize;
        self.routes[cell + RouteCell::DISTANCE] = select(node == origin, 0, UNREACHABLE);
        self.routes[cell + RouteCell::EDGE] = u32::MAX;
        self.routes[cell + RouteCell::CARRIER] = ROAD;
        self.routes[cell + RouteCell::FEE] = 0;
        self.routes[cell + RouteCell::VISITS] = 0;
        self.routes[cell + RouteCell::FOREIGN] = select(node == origin, 0, UNREACHABLE);
    }

    fn settle_route(&mut self, row: u32, node: u32) {
        self.routes[(row + node * RouteCell::WORDS as u32 + RouteCell::SETTLED as u32) as usize] =
            1;
    }

    fn relax_route(
        &mut self,
        levels: &LedgerColumn<'_>,
        row: u32,
        carrier: u32,
        origin: u32,
        nearest: &RouteCandidate,
        edge: u32,
        from: u32,
        to: u32,
    ) {
        let owner = self.segment(edge, SegmentRecord::OWNER);
        let firm = self.company(owner, CompanyRecord::FIRM);
        let operating = levels.number(firm);
        let connected = self.access_rights[(carrier * self.company_count + owner) as usize] > 0
            && (from == nearest.node || to == nearest.node)
            && self.segment(edge, SegmentRecord::ORDINAL) < operating
            && (nearest.node != origin || owner == carrier);
        let target = select(from == nearest.node, to, from);
        let destination = (row + target * RouteCell::WORDS as u32) as usize;
        let distance = nearest.distance + self.segment(edge, SegmentRecord::LENGTH);
        let foreign_owner = self.foreign_owner(owner, carrier);
        let foreign =
            nearest.foreign + select(foreign_owner, self.segment(edge, SegmentRecord::LENGTH), 0);
        let improve = connected
            && (foreign < self.routes[destination + RouteCell::FOREIGN]
                || foreign == self.routes[destination + RouteCell::FOREIGN]
                    && distance < self.routes[destination + RouteCell::DISTANCE]);
        if improve {
            self.routes[destination + RouteCell::DISTANCE] = distance;
            self.routes[destination + RouteCell::EDGE] = edge;
            self.routes[destination + RouteCell::CARRIER] = carrier;
            self.routes[destination + RouteCell::FOREIGN] = foreign;
        }
    }

    fn finish_route(&mut self, row: u32, node: u32, origin: u32, carrier: u32) {
        let cell = (row + node * RouteCell::WORDS as u32) as usize;
        if self.routes[cell + RouteCell::CARRIER] < self.company_count {
            let traversal = FreightRoute {
                days: 0,
                fee: 0,
                origin,
                destination: node,
                carrier,
                foreign_distance: 0,
            }
            .traverse(&*self);
            self.routes[cell + RouteCell::FEE] = traversal.fee;
            self.routes[cell + RouteCell::VISITS] =
                max(min(traversal.visits, max(traversal.segments, 1)), 1);
        }
    }

    pub(super) fn rebuild_routes(&mut self, levels: &LedgerColumn<'_>) {
        let invocation = ABSOLUTE_POS as u32;
        let nodes = self.nodes;
        let pair = self.route_pair(invocation);
        let carrier = pair / max(nodes, 1);
        let dirty = self.carrier_dirty(carrier);
        if invocation < self.route_rows && dirty {
            let origin = pair % nodes;
            let row = invocation * nodes * RouteCell::WORDS as u32;
            let incidence = self.incidence();
            for node in 0..nodes {
                self.reset_route(row, node, origin);
            }
            let mut remaining = u32::cast_from(nodes);
            while remaining > 0 {
                let mut nearest = RouteCandidate::none(nodes);
                for node in 0..nodes {
                    nearest.consider(
                        &self.routes,
                        (row + node * RouteCell::WORDS as u32) as usize,
                        node,
                    );
                }
                remaining = select(nearest.node < nodes, remaining - 1, 0);
                if nearest.node < nodes {
                    self.settle_route(row, nearest.node);
                    let incident = self.incident_segments(incidence, nearest.node);
                    for entry in incident.start..incident.end {
                        let edge = self.table_entry(entry);
                        let from = self.segment(edge, SegmentRecord::FROM);
                        let to = self.segment(edge, SegmentRecord::TO);
                        self.relax_route(levels, row, carrier, origin, &nearest, edge, from, to);
                    }
                }
            }
            for node in 0..nodes {
                self.finish_route(row, node, origin, carrier);
            }
        }
    }

    pub(super) fn rebuild_routes_plane(&mut self, levels: &LedgerColumn<'_>) {
        let invocation = ABSOLUTE_POS as u32 / comptime!(ROUTE_PLANE);
        let lane = UNIT_POS_PLANE;
        let nodes = self.nodes;
        let pair = self.route_pair(invocation);
        let carrier = pair / max(nodes, 1);
        let dirty = self.carrier_dirty(carrier);
        if invocation < self.route_rows && dirty {
            let origin = pair % nodes;
            let row = invocation * nodes * RouteCell::WORDS as u32;
            let incidence = self.incidence();
            let mut owned = lane;
            while owned < nodes {
                self.reset_route(row, owned, origin);
                owned += comptime!(ROUTE_PLANE);
            }
            let mut remaining = u32::cast_from(nodes);
            while remaining > 0 {
                let mut candidate = RouteCandidate::none(nodes);
                let mut node = lane;
                while node < nodes {
                    candidate.consider(
                        &self.routes,
                        (row + node * RouteCell::WORDS as u32) as usize,
                        node,
                    );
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
                            self.relax_route(
                                levels, row, carrier, origin, &nearest, edge, from, to,
                            );
                        }
                    }
                }
            }
            sync_plane_storage();
            let mut node = lane;
            while node < nodes {
                self.finish_route(row, node, origin, carrier);
                node += comptime!(ROUTE_PLANE);
            }
        }
    }
}
