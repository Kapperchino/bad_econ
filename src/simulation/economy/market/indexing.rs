use crate::domain::{RetailAccount, enterprise::EnterpriseState};
use crate::simulation::economy::*;
use crate::simulation::system::{Partitioning, Pipeline};

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct IndexInput {
    pub config: EconomySettings,
    pub spatial: Box<[u32]>,
    pub scratch: Box<[u32]>,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
}

#[derive(CubeType)]
pub(in crate::simulation) struct IndexTiles {
    pub config: EconomyConfig,
    pub spatial: Words,
    pub scratch: Words,
    pub control: Box<[u32]>,
    pub parameters: EconomyParameters,
}

#[cube]
impl IndexTiles {
    pub(in crate::simulation) fn of(input: IndexInput) -> IndexTiles {
        IndexTiles {
            config: EconomyConfig::of(input.config),
            spatial: Words::buffer(&input.spatial),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            parameters: input.parameters,
        }
    }
}

pub(in crate::simulation) struct StoreOffsets;
pub(in crate::simulation) struct StoreMembers;

pub(in crate::simulation) type MarketIndex =
    Pipeline<IndexInput, gpu_passes![StoreOffsets, StoreMembers]>;

#[cube]
impl GpuPass<IndexInput> for StoreOffsets {
    type Output = IndexTiles;

    fn execute(input: IndexInput, space: &Partitioning) -> IndexTiles {
        let mut input = IndexTiles::of(input);
        input.parameters.refresh(&mut input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if input.control[LATCH_WORD] == 0 {
                    index_offsets(
                        &input.config,
                        &mut input.spatial,
                        &mut input.scratch,
                        &input.parameters,
                        members.item,
                        &members,
                    );
                }
            }
        }
        input
    }
}

#[cube]
impl GpuPass<IndexTiles> for StoreMembers {
    type Output = ();

    fn execute(mut input: IndexTiles, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if input.control[LATCH_WORD] == 0 {
                    index_fill(
                        &input.config,
                        &mut input.spatial,
                        &mut input.scratch,
                        &input.parameters,
                        members.item,
                        &members,
                    );
                }
            }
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
    tables: &MarketTables,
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
                        || household_production::offers(tables, economy, firm, good)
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

    fn cell_start(&self, cell: u32) -> u32 {
        cell
    }

    fn ranked_seller(&self, rank: u32) -> u32 {
        self.segments.total(SpatialSegment::Sellers) + rank
    }

    pub(in crate::simulation::economy) fn discovery_quote(&self, block: u32) -> u32 {
        self.segments.discovery() + block
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_count(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    spatial: &mut Words,
    scratch: &mut Words,
    parameters: &EconomyParameters,
    member: u32,
    members: &Members,
) {
    let config = economy.ledger.config;
    let segment = index_segment(config, parameters);
    let listed = spatial.get(segment.total());
    let mut eligible = 0u32;
    if member < listed {
        let firm = spatial.get(segment.member(member));
        eligible = u32::cast_from(discoverable(tables, economy, parameters, firm));
    }
    let prefix = parallel::scan_prefix(eligible, comptime!(parameters.scan), members);
    if member < config.actors {
        scratch.set(index_rank(config, member), prefix.inclusive);
    }
    let block = members.group;
    if members.unit == 0 && block < ceildiv(config.actors, members.width) {
        scratch.set(index_block(config, block), prefix.total);
    }
}

#[cube]
fn index_rank(config: &EconomyConfig, member: u32) -> u32 {
    scratch_slot(ScratchRegion::INDEX_RANKS, config.actors, member)
}

#[cube]
fn index_block(config: &EconomyConfig, block: u32) -> u32 {
    scratch_slot(ScratchRegion::INDEX_BLOCKS, config.actors, block)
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
fn index_offset(
    config: &EconomyConfig,
    scratch: &mut Words,
    listed: u32,
    members: &Members,
) -> u32 {
    let mut offset = 0u32;
    if listed > 0 {
        let member = listed - 1;
        offset = scratch.get(index_rank(config, member));
        let block = member / members.width;
        if block > 0 {
            offset += scratch.get(index_block(config, block - 1));
        }
    }
    offset
}

#[cube]
pub(in crate::simulation::economy) fn index_offsets(
    config: &EconomyConfig,
    spatial: &mut Words,
    scratch: &mut Words,
    parameters: &EconomyParameters,
    cell: u32,
    members: &Members,
) {
    let slots = SellerSlots::new(config);
    if slots.has_cell_start(cell) {
        let segment = index_segment(config, parameters);
        let member = spatial.get(segment.cell(cell));
        spatial.set(
            slots.cell_start(cell),
            index_offset(config, scratch, member, members),
        );
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_fill(
    config: &EconomyConfig,
    spatial: &mut Words,
    scratch: &mut Words,
    parameters: &EconomyParameters,
    member: u32,
    members: &Members,
) {
    let slots = SellerSlots::new(config);
    let segment = index_segment(config, parameters);
    let listed = spatial.get(segment.total());
    if member < listed {
        let mut previous = 0u32;
        if members.unit > 0 {
            previous = scratch.get(index_rank(config, member) - 1);
        }
        if scratch.get(index_rank(config, member)) > previous {
            let offset = index_offset(config, scratch, member + 1, members);
            spatial.set(
                slots.ranked_seller(offset),
                spatial.get(segment.member(member)),
            );
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn index_prices(
    economy: &EconomyView<'_>,
    spatial: &mut Words,
    good: u32,
    members: &Members,
) {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let sellers = SpatialView::new(&*spatial, config);
    let count = sellers.seller_count();
    let block = members.group;
    let mut quote = max_word();
    let mut member = block * DISCOVERY_BLOCK + members.unit;
    while member < min((block + 1) * DISCOVERY_BLOCK, count) {
        let actor = sellers.seller(member);
        quote = min(quote, pricing::posted_price(economy, actor, good));
        member += members.width;
    }
    let minimum = parallel::reduce::<u32>(quote, comptime!(Reduction::Minimum), members);
    if members.unit == 0 && block * DISCOVERY_BLOCK < count {
        spatial.set(
            SellerSlots::new(config).discovery_quote(block) as u32,
            minimum,
        );
    }
}
