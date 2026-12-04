use crate::domain::{RetailAccount, enterprise::EnterpriseState};
use crate::simulation::economy::*;
use crate::simulation::system::Pipeline;

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct IndexInput {
    pub config: EconomyConfig,
    pub spatial: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub parameters: EconomyParameters,
}

pub(in crate::simulation) struct StoreOffsets;
pub(in crate::simulation) struct StoreMembers;

pub(in crate::simulation) type MarketIndex =
    Pipeline<IndexInput, gpu_passes![StoreOffsets, StoreMembers]>;

#[cube]
impl GpuPass<IndexInput> for StoreOffsets {
    type Output = IndexInput;

    fn execute(mut input: IndexInput) -> IndexInput {
        input.parameters.refresh(&mut input.config);
        if input.control[LATCH_WORD].load() == 0 {
            index_offsets(
                &input.config,
                &mut input.spatial,
                &mut input.scratch,
                &input.parameters,
                grid_position() as u32,
            );
        }
        input
    }
}

#[cube]
impl GpuPass<IndexInput> for StoreMembers {
    type Output = ();

    fn execute(mut input: IndexInput) {
        if input.control[LATCH_WORD].load() == 0 {
            index_fill(
                &input.config,
                &mut input.spatial,
                &mut input.scratch,
                &input.parameters,
                grid_position() as u32,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Listing {
    Shops,
    Producers,
    Suppliers,
}

impl Listing {
    fn of(market: MarketFlag, stores: Feature) -> Self {
        match (market, stores) {
            (MarketFlag::Consumer(_) | MarketFlag::Household, Feature::Enabled) => Self::Shops,
            (MarketFlag::Input(InputMarket::Construction), _) => Self::Producers,
            _ => Self::Suppliers,
        }
    }
}

#[cube]
pub(super) fn discoverable(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    firm: u32,
) -> bool {
    let market = comptime!(parameters.market);
    match market {
        MarketFlag::Labor => economy.ledger.number(Field::Slots, firm) > 0,
        MarketFlag::Input(_) | MarketFlag::Consumer(_) | MarketFlag::Household => {
            let good = parameters.traded_good();
            let distributor = pricing::merchant(&economy.ledger, firm);
            let k = economy.actors.kind(firm);
            let status = economy.ledger.code::<EnterpriseState>(firm);
            let producer = !k.is_household()
                && k.output() == good
                && status.before(EnterpriseState::Liquidating);
            match comptime!(Listing::of(market, economy.ledger.config.separate_stores)) {
                Listing::Shops => {
                    pricing::shop(&economy.ledger, firm)
                        && status.before(EnterpriseState::Liquidating)
                }
                Listing::Producers => producer && !distributor,
                Listing::Suppliers => {
                    producer
                        || household_production::offers(economy, firm, good)
                        || (distributor
                            && ((firm + parameters.day + good)
                                % economy.ledger.config.retail_rotation
                                == 0
                                || !equal(
                                    economy.ledger.value_at(
                                        pricing::retail_field(
                                            economy.ledger.config,
                                            good,
                                            comptime!(RetailAccount::Demand),
                                        ),
                                        firm,
                                    ),
                                    zero(),
                                ))
                            && status.before(EnterpriseState::Liquidating))
                }
            }
        }
        MarketFlag::Payroll | MarketFlag::Distribution => false,
    }
}

#[cube]
pub(in crate::simulation::economy) fn market_grid(config: &EconomyConfig) -> SpatialGrid {
    SpatialGrid {
        side: config.spatial_side,
        tile: config.search_radius,
    }
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct SellerSlots {
    cells: u32,
    segments: SpatialSegments,
}

#[cube]
impl SellerSlots {
    pub(in crate::simulation::economy) fn new(config: &EconomyConfig) -> SellerSlots {
        let cells = market_grid(config).cell_count();
        SellerSlots {
            cells,
            segments: SpatialSegments::new(cells, config.actors),
        }
    }

    fn has_cell_start(&self, cell: u32) -> bool {
        cell <= self.cells
    }

    fn cell_start(&self, cell: u32) -> usize {
        cell as usize
    }

    fn ranked_seller(&self, rank: u32) -> usize {
        (self.segments.total(SpatialSegment::Sellers) + rank) as usize
    }

    pub(in crate::simulation::economy) fn discovery_quote(&self, block: u32) -> usize {
        (self.segments.discovery() + block) as usize
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_count(
    economy: &EconomyView<'_>,
    spatial: &mut [u32],
    scratch: &mut [u32],
    parameters: &EconomyParameters,
    member: u32,
) {
    let config = economy.ledger.config;
    let segment = index_segment(config, parameters);
    let members = spatial[segment.total()];
    let mut eligible = 0u32;
    if member < members {
        let firm = spatial[segment.member(member)];
        eligible = u32::cast_from(discoverable(economy, parameters, firm));
    }
    let prefix = parallel::scan_prefix(eligible, comptime!(parameters.scan));
    if member < config.actors {
        scratch[index_rank(config, member)] = prefix.inclusive;
    }
    let block = grid_cube() as u32;
    if UNIT_POS == 0 && block < ceildiv(config.actors, CUBE_DIM) {
        scratch[index_block(config, block)] = prefix.total;
    }
}

#[cube]
fn index_rank(config: &EconomyConfig, member: u32) -> usize {
    scratch_slot(ScratchRegion::INDEX_RANKS, config.actors, member) as usize
}

#[cube]
fn index_block(config: &EconomyConfig, block: u32) -> usize {
    scratch_slot(ScratchRegion::INDEX_BLOCKS, config.actors, block) as usize
}

#[cube]
fn index_segment(config: &EconomyConfig, parameters: &EconomyParameters) -> SegmentCells {
    let cells = market_grid(config).cell_count();
    let good = parameters.traded_good();
    let households =
        good == good_word(Good::Bread) && comptime!(config.home_mode == Feature::Disabled);
    let segments = SpatialSegments::new(cells, config.actors);
    let part = select(
        households,
        comptime!(SpatialSegment::Actors as u32),
        comptime!(SpatialSegment::Firms as u32),
    );
    SegmentCells::new(segments.part(part), cells)
}

#[cube]
fn index_offset(config: &EconomyConfig, scratch: &mut [u32], members: u32) -> u32 {
    let mut offset = 0u32;
    if members > 0 {
        let member = members - 1;
        offset = scratch[index_rank(config, member)];
        let block = member / CUBE_DIM;
        if block > 0 {
            offset += scratch[index_block(config, block - 1)];
        }
    }
    offset
}

#[cube]
pub(in crate::simulation::economy) fn index_offsets(
    config: &EconomyConfig,
    spatial: &mut [u32],
    scratch: &mut [u32],
    parameters: &EconomyParameters,
    cell: u32,
) {
    let slots = SellerSlots::new(config);
    if slots.has_cell_start(cell) {
        let segment = index_segment(config, parameters);
        let member = spatial[segment.cell(cell)];
        spatial[slots.cell_start(cell)] = index_offset(config, scratch, member);
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_fill(
    config: &EconomyConfig,
    spatial: &mut [u32],
    scratch: &mut [u32],
    parameters: &EconomyParameters,
    member: u32,
) {
    let slots = SellerSlots::new(config);
    let segment = index_segment(config, parameters);
    let members = spatial[segment.total()];
    if member < members {
        let mut previous = 0u32;
        if UNIT_POS > 0 {
            previous = scratch[index_rank(config, member) - 1];
        }
        if scratch[index_rank(config, member)] > previous {
            let offset = index_offset(config, scratch, member + 1);
            spatial[slots.ranked_seller(offset)] = spatial[segment.member(member)];
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_prices(
    economy: &EconomyView<'_>,
    spatial: &mut [u32],
    good: u32,
) {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let sellers = SpatialView::new(&*spatial, config);
    let count = sellers.seller_count();
    let block = grid_cube() as u32;
    let mut quote = max_word();
    let mut member = block * DISCOVERY_BLOCK + UNIT_POS;
    while member < min((block + 1) * DISCOVERY_BLOCK, count) {
        let actor = sellers.seller(member);
        quote = min(quote, pricing::posted_price(economy, actor, good));
        member += CUBE_DIM;
    }
    let minimum = parallel::reduce::<u32>(quote, comptime!(Reduction::Minimum));
    if UNIT_POS == 0 && block * DISCOVERY_BLOCK < count {
        spatial[SellerSlots::new(config).discovery_quote(block)] = minimum;
    }
}
