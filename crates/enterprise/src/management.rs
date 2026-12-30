use bad_econ_agents::{
    production::{
        enterprises,
        handicrafts::{self, Crafts},
    },
    property,
};
use bad_econ_compute::{
    Device,
    storage::{codes::code_word, layout::LOW_WORD, words::*},
};
use bad_econ_core::{
    index::Partition,
    system,
    system::Clock,
    table,
    table::{Reading, Ref, Unique},
    world::TableStore,
};
use bad_econ_domain::{ActorRows, Good, Row, enterprise::EnterpriseState, handicrafts::Handicraft};
use bad_econ_markets::market::{eligibility::Marketplace, news::Board};
use bad_econ_world::{
    configuration::{EconomyConfig, HomeProduction, MarketTables},
    host::Control,
    kinds::{Kind, KindExpand},
    tables::{Actor, ActorRow, ActorView, Actors, Firms, Profiles, Regions},
};
use cubecl::prelude::*;

#[table]
pub struct Owner {
    household: Unique<Actor>,
}

#[table]
pub struct OwnedFirm {
    owner: Ref<Owner>,
    firm: Unique<Actor>,
}

#[derive(Clone, Copy)]
struct Holding {
    owner: u32,
    firm: u32,
}

pub fn holdings(device: &Device, actors: &ActorRows) -> [TableStore; 2] {
    let holder = |firm: usize| {
        let Row(owner) = actors.at(firm).owner;
        owner as u32
    };
    let mut owners = actors.firm_indices().map(holder).collect::<Vec<_>>();
    owners.sort_unstable();
    owners.dedup();
    let holdings = actors
        .firm_indices()
        .map(|firm| Holding {
            owner: owners.partition_point(|&owner| owner < holder(firm)) as u32,
            firm: firm as u32,
        })
        .collect::<Vec<_>>();
    [
        TableStore::filled::<Owner, OwnerMirror, _>(device, &owners, |owners, row, &household| {
            owners.set_household(row, household);
        }),
        TableStore::filled::<OwnedFirm, OwnedFirmMirror, _>(
            device,
            &holdings,
            |firms, row, holding| {
                firms.set_owner(row, holding.owner);
                firms.set_firm(row, holding.firm);
            },
        ),
    ]
}

#[system(over = Owner)]
pub fn assign_owner_firms(
    row: OwnerRow,
    firms: OwnedFirms,
    actors: Actors,
    held: Partition<owned_firm::owner>,
    clock: Clock,
) {
    let owner = row.id().row();
    let mut household = actors.claim(row.household());
    let count = held.count(owner);
    let mut active = 0;
    for offset in 0..count {
        let firm = firms
            .at(held.nth(owner, (offset + clock.day()) % count))
            .firm();
        let status = actors
            .at(firm.target())
            .enterprise_status()
            .extract(LOW_WORD);
        if status != code_word::<EnterpriseState>(EnterpriseState::Closed) && active == 0 {
            active = firm.row() + 1;
        }
    }
    let living = household.living_members();
    household.set_investment_firm(ticks(select(equal(living, zero()), 0, active), 0));
}

#[cube]
fn open(actors: &Actors, firm: Ref<Actor>) -> bool {
    actors.at(firm).enterprise_status().extract(LOW_WORD)
        != code_word::<EnterpriseState>(EnterpriseState::Closed)
}

#[derive(CubeType)]
struct Neighbors<'a> {
    actors: &'a Actors,
    firms: &'a Firms,
    regions: &'a Regions,
    board: &'a Board,
    crafts: &'a Crafts,
}

#[cube]
impl<'a> Neighbors<'a> {
    fn new(
        actors: &'a Actors,
        firms: &'a Firms,
        regions: &'a Regions,
        board: &'a Board,
        crafts: &'a Crafts,
    ) -> Self {
        Neighbors::<'a> {
            actors,
            firms,
            regions,
            board,
            crafts,
        }
    }
}

#[system(over = Owner)]
pub fn manage_firms(
    row: OwnerRow,
    owned: OwnedFirms,
    held: Partition<owned_firm::owner>,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    regions: Regions,
    board: Board,
    crafts: Crafts,
    mut control: Control,
    clock: Clock,
) {
    let day = clock.day();
    let control = &mut control.words;
    let owner = row.id().row();
    let mut household = actors.claim(row.household());
    let market = Marketplace::new(&tables, &config, &profiles);
    let neighbors = Neighbors::new(&actors, &firms, &regions, &board, &crafts);
    let count = held.count(owner);
    let mut managers = household.living_members().extract(LOW_WORD);
    for offset in 0..count {
        let venture = owned.at(held.nth(owner, (offset + day) % count)).firm();
        if managers > 0 && open(&actors, venture.target()) {
            managers -= 1;
            if comptime!(config.home_production == HomeProduction::Available) {
                expand_owned_firm(&market, &neighbors, &household.view(), venture, control);
                equip_owned_firm(&market, &neighbors, &mut household, venture, day);
                practise_crafts(&market, &neighbors, &mut household, venture, day);
            }
            raise_own_workshop(&market, &neighbors, &mut household, venture);
        }
    }
}

#[cube]
fn expand_owned_firm(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    owner: &ActorView,
    venture: Unique<Actor>,
    control: &mut [u32],
) {
    let mut firm = neighbors.actors.claim(venture);
    let growth = enterprises::Expansion::plan(
        market.tables,
        market.config,
        market.profiles,
        &firm.view(),
        &neighbors.firms.of(venture.target()),
        control,
    );
    enterprises::expand(
        market.config,
        market.profiles,
        neighbors.regions,
        owner.id().row(),
        &mut firm,
        &growth,
    );
}

#[cube]
fn equip_owned_firm(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    owner: &mut ActorRow,
    venture: Unique<Actor>,
    day: u32,
) {
    let home = market.profiles.at(Ref::beside(owner.id())).location();
    if !neighbors.board.names_seller(home, Good::Tools, day) {
        let mut firm = neighbors.actors.claim(venture);
        property::bring_tools(market.config, market.profiles, &mut firm, owner);
    }
}

#[cube]
fn practise_crafts(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    farmer: &mut ActorRow,
    venture: Unique<Actor>,
    day: u32,
) {
    let turn = day + market.profiles.at(Ref::beside(farmer.id())).sequence();
    if turn.is_multiple_of(comptime!(Handicraft::DAYS_APART)) {
        let mut farm = neighbors.actors.claim(venture);
        handicrafts::practise(neighbors.crafts, market.profiles, &mut farm, farmer);
    }
}

#[cube]
fn raise_own_workshop(
    market: &Marketplace<'_>,
    neighbors: &Neighbors<'_>,
    owner: &mut ActorRow,
    venture: Unique<Actor>,
) {
    let mut firm = neighbors.actors.claim(venture);
    let trade = market.profiles.at(Ref::beside(firm.id())).kind();
    if trade.produces(Good::Construction) {
        property::build_by_hand(market.config, &mut firm, owner);
    }
}
