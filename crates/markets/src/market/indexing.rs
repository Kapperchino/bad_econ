use crate::*;
use bad_econ_compute::system::Partitioning;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::{RetailAccount, enterprise::EnterpriseState};
use bad_econ_world::host::{Books, Control};
use bad_econ_world::tables::{actor, firm};

#[derive(CubeType, CubeLaunch)]
pub struct IndexInput {
    pub spatial: Words,
    pub scratch: Words,
    pub parameters: EconomyParameters,
}

#[system(raw)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::slots,
    Actor::stock_coverage,
    Actor::wage
))]
pub fn index_market_sellers(
    mut books: Books,
    control: Control,
    mut input: Config<IndexInput>,
    space: &Partitioning,
) {
    input.value.parameters.refresh(&mut books.config);
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            if market::is_open(&control.words) {
                index_offsets(
                    &books.config,
                    &mut input.value.spatial,
                    &mut input.value.scratch,
                    &input.value.parameters,
                    members.item,
                    &members,
                );
            }
        }
    }
    for group in space {
        for unit in &group {
            let members = Members::of(space, &unit);
            if market::is_open(&control.words) {
                index_fill(
                    &books.config,
                    &mut input.value.spatial,
                    &mut input.value.scratch,
                    &input.value.parameters,
                    members.item,
                    &members,
                );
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
    fn of(market: MarketFlag, stores: StoreNetwork) -> Self {
        match (market, stores) {
            (MarketFlag::Consumer(_) | MarketFlag::Household, StoreNetwork::Separate) => {
                Self::Shops
            }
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
                && k.bits() == good
                && status.before(EnterpriseState::Liquidating);
            match comptime!(Listing::of(market, economy.ledger.config.store_network)) {
                Listing::Shops => {
                    pricing::shop(&economy.ledger, firm)
                        && status.before(EnterpriseState::Liquidating)
                }
                Listing::Producers => producer && !distributor,
                Listing::Suppliers => {
                    producer
                        || eligibility::offers(tables, economy, firm, good)
                        || (distributor
                            && ((firm + parameters.day + good)
                                .is_multiple_of(economy.ledger.config.retail_rotation)
                                || !equal(
                                    economy.ledger.value_at(
                                        LedgerField::retail(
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
        MarketFlag::Payroll => false,
    }
}

#[cube]
pub(crate) fn market_grid(config: &EconomyConfig) -> SpatialGrid {
    SpatialGrid {
        side: config.spatial_side,
        tile: config.search_radius,
    }
}

#[derive(CubeType, Clone, Copy)]
pub(crate) struct SellerSlots {
    cells: u32,
    segments: SpatialSegments,
}

#[cube]
impl SellerSlots {
    pub(crate) fn new(config: &EconomyConfig) -> SellerSlots {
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

    pub(crate) fn discovery_quote(&self, block: u32) -> u32 {
        self.segments.discovery() + block
    }
}

#[cube]
pub fn index_count(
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
    scratch_slot(ScratchRegion::IndexRanks, config.actors, member)
}

#[cube]
fn index_block(config: &EconomyConfig, block: u32) -> u32 {
    scratch_slot(ScratchRegion::IndexBlocks, config.actors, block)
}

#[cube]
fn index_segment(config: &EconomyConfig, parameters: &EconomyParameters) -> SegmentCells {
    let cells = market_grid(config).cell_count();
    let good = parameters.traded_good();
    let households = good == good_word(Good::Bread)
        && comptime!(config.home_production == HomeProduction::Unavailable);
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
pub(crate) fn index_offsets(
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
pub(crate) fn index_fill(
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
