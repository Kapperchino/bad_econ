use super::*;

#[derive(CubeType, Clone, Copy)]
pub(super) struct CandidateRank {
    pub active: u32,
    pub score: Ticks,
}

const COUNT_BITS: u32 = 16;
const COUNT_MASK: u32 = (1 << COUNT_BITS) - 1;

#[derive(CubeType, Clone, Copy)]
pub(super) struct PackedCounts {
    pub bits: u32,
}

#[cube]
impl PackedCounts {
    pub(super) fn pack(low: u32, high: u32) -> Self {
        PackedCounts {
            bits: low | (high << COUNT_BITS),
        }
    }

    pub(super) fn of(bits: u32) -> Self {
        PackedCounts { bits }
    }

    pub(super) fn low(&self) -> u32 {
        self.bits & COUNT_MASK
    }

    pub(super) fn high(&self) -> u32 {
        self.bits >> COUNT_BITS
    }
}

#[derive(CubeType)]
struct CandidateTree {
    scores: Shared<[u64]>,
    lanes: Shared<[u32]>,
}

#[cube]
impl workgroup::TreeStorage for CandidateTree {
    fn merge(&mut self, destination: usize, source: usize) {
        let preferred = self.scores[source] < self.scores[destination]
            || (self.scores[source] == self.scores[destination]
                && self.lanes[source] < self.lanes[destination]);
        if preferred {
            self.scores[destination] = self.scores[source];
            self.lanes[destination] = self.lanes[source];
        }
    }
}

#[cube]
pub(super) fn group_winner(
    rank: CandidateRank,
    #[comptime] mode: parallel::ScanMode,
    members: &Members,
) -> u32 {
    let mut winner = no_actor();
    if comptime!(mode == parallel::ScanMode::Plane) {
        let local = plane_winner(rank, members);
        if members.width <= PLANE_DIM {
            winner = local.lane;
        } else {
            let mut scores = WorkgroupTree::planes::<u64>();
            let mut lanes = WorkgroupTree::planes::<u32>();
            if UNIT_POS_PLANE == 0 {
                scores[(members.unit / PLANE_DIM) as usize] = local.score;
                lanes[(members.unit / PLANE_DIM) as usize] = local.lane;
            }
            sync_storage();
            let mut best = u64::new(-1);
            for plane in 0..ceildiv(members.width, PLANE_DIM) {
                let score = scores[plane as usize];
                let lane = lanes[plane as usize];
                if score < best || score == best && lane < winner {
                    best = score;
                    winner = lane;
                }
            }
            sync_cube();
        }
    } else {
        let score = native(rank.score);
        let mut tree = CandidateTree {
            scores: WorkgroupTree::lanes::<u64>(select(rank.active > 0, score, u64::MAX), members),
            lanes: WorkgroupTree::lanes::<u32>(
                select(rank.active > 0, members.unit, NO_ACTOR),
                members,
            ),
        };
        WorkgroupTree::reduce::<CandidateTree>(&mut tree, members);
        winner = tree.lanes[0usize];
        sync_cube();
    }
    winner
}

#[derive(CubeType)]
pub(super) struct RankedLane {
    pub lane: u32,
    pub score: u64,
}

#[cube]
pub(super) fn plane_winner(rank: CandidateRank, members: &Members) -> RankedLane {
    let high = select(rank.active > 0, rank.score.extract(HIGH_WORD), u32::MAX);
    let minimum_high = plane_min(high);
    let low = select(
        rank.active > 0 && high == minimum_high,
        rank.score.extract(LOW_WORD),
        u32::MAX,
    );
    let minimum_low = plane_min(low);
    RankedLane {
        lane: plane_min(select(
            rank.active > 0 && high == minimum_high && low == minimum_low,
            members.unit,
            NO_ACTOR,
        )),
        score: u64::cast_from(minimum_low) | (u64::cast_from(minimum_high) << 32),
    }
}

#[cube]
fn select_plane_proposal(proposal: &mut MarketProposal, offer: &Candidate, firm: u32, winner: u32) {
    proposal.peer = plane_shuffle(firm, winner);
    proposal.quantity = ticks(
        plane_shuffle(offer.quantity.extract(LOW_WORD), winner),
        plane_shuffle(offer.quantity.extract(HIGH_WORD), winner),
    );
    proposal.trip = plane_shuffle(offer.trip, winner);
}

#[derive(CubeType)]
pub(super) struct MatchSelection {
    pub proposal: MarketProposal,
    pub score: Ticks,
    pub fallback: MarketProposal,
    pub fallback_score: Ticks,
    pub considered: u32,
    pub limit: u32,
}

#[cube]
impl MatchSelection {
    pub(super) fn new(limit: u32) -> Self {
        MatchSelection {
            proposal: MarketProposal::none(),
            score: ticks(u32::MAX, u32::MAX),
            fallback: MarketProposal::none(),
            fallback_score: ticks(u32::MAX, u32::MAX),
            considered: 0,
            limit,
        }
    }

    fn choose(&mut self, candidates: &CandidateTile, slot: usize) {
        self.proposal.peer = candidates.firm[slot];
        self.proposal.quantity = candidates.quantity[slot];
        self.proposal.trip = candidates.trip[slot];
        self.score = candidates.score[slot];
    }

    fn remember_empty(&mut self, candidates: &CandidateTile, slot: usize) {
        self.fallback.peer = candidates.firm[slot];
        self.fallback.quantity = candidates.quantity[slot];
        self.fallback.trip = candidates.trip[slot];
        self.fallback_score = candidates.score[slot];
    }

    pub(super) fn rank_indexed(
        &mut self,
        candidates: &CandidateTile,
        offer: &Candidate,
        parameters: &EconomyParameters,
        control: &mut [u32],
        window: &CandidateWindow,
        members: &Members,
    ) {
        let eligible = u32::cast_from(offer.eligible);
        let score = offer.score;
        let counted = eligible * u32::cast_from(score.extract(HIGH_WORD) == 0);
        let improving =
            eligible * u32::cast_from(self.proposal.peer == NO_ACTOR || lt(score, self.score));
        let prefix = parallel::scan_prefix(
            PackedCounts::pack(counted, improving).bits,
            comptime!(parameters.scan),
            members,
        );
        let inclusive = PackedCounts::of(prefix.inclusive);
        let total = PackedCounts::of(prefix.total);
        let remaining = self.limit - self.considered;
        let included =
            u32::cast_from(window.includes_lane(members) && inclusive.low() - counted < remaining);
        if included == 1 {
            candidates.record_faults(members.unit as usize, control);
        }
        if total.high() > 0 {
            let winner = group_winner(
                CandidateRank {
                    active: improving * included,
                    score,
                },
                comptime!(parameters.scan),
                members,
            );
            if winner != NO_ACTOR {
                let slot = winner as usize;
                self.choose(candidates, slot);
            }
        }
        if self.proposal.peer == NO_ACTOR {
            let fallback = group_winner(
                CandidateRank {
                    active: u32::cast_from(offer.empty) * included,
                    score,
                },
                comptime!(parameters.scan),
                members,
            );
            if fallback != NO_ACTOR {
                let slot = fallback as usize;
                let score = candidates.score[slot];
                if lt(score, self.fallback_score) {
                    self.remember_empty(candidates, slot);
                }
            }
        }
        self.considered += min(total.low(), remaining);
    }

    pub(super) fn rank_plane(
        &mut self,
        candidates: &CandidateTile,
        offer: &Candidate,
        firm: u32,
        control: &mut [u32],
        window: &CandidateWindow,
        members: &Members,
    ) {
        let eligible = u32::cast_from(offer.eligible);
        let counted = eligible * u32::cast_from(offer.score.extract(HIGH_WORD) == 0);
        let preceding = plane_exclusive_sum(counted);
        let visited = window.includes_lane(members) && preceding < self.limit - self.considered;
        if visited {
            candidates.record_faults(members.unit as usize, control);
        }
        let included = u32::cast_from(visited);
        let total = plane_sum(counted * included);
        let score = offer.score;
        let winner = plane_winner(
            CandidateRank {
                active: eligible * included,
                score,
            },
            members,
        );
        let fallback = plane_winner(
            CandidateRank {
                active: u32::cast_from(offer.empty) * included,
                score,
            },
            members,
        );
        if winner.lane != NO_ACTOR {
            let value = winner.score;
            let score = ticks(value as u32, (value >> 32) as u32);
            if lt(score, self.score) || self.proposal.peer == NO_ACTOR {
                select_plane_proposal(&mut self.proposal, offer, firm, winner.lane);
                self.score = score;
            }
        }
        if fallback.lane != NO_ACTOR {
            let score = ticks(fallback.score as u32, (fallback.score >> 32) as u32);
            if lt(score, self.fallback_score) {
                select_plane_proposal(&mut self.fallback, offer, firm, fallback.lane);
                self.fallback_score = score;
            }
        }
        self.considered += total;
    }

    pub(super) fn rank_serial(
        &mut self,
        candidates: &mut CandidateTile,
        control: &mut [u32],
        window: &CandidateWindow,
        members: &Members,
    ) {
        if members.unit == 0 {
            let mut slot = 0usize;
            while slot < window.slots() && self.considered < self.limit {
                candidates.record_faults(slot, control);
                let score = candidates.score[slot];
                if candidates.empty[slot] != 0 && lt(score, self.fallback_score) {
                    self.remember_empty(&*candidates, slot);
                }
                let eligible = candidates.eligible[slot] != 0;
                if eligible && (lt(score, self.score) || self.proposal.peer == NO_ACTOR) {
                    self.choose(&*candidates, slot);
                }
                self.considered += u32::cast_from(eligible && score.extract(HIGH_WORD) == 0);
                slot += 1;
            }
            candidates.publish_search(self.considered);
        }
        sync_cube();
        self.considered = candidates.considered();
    }
}
