use crate::{
    spatial::SpatialGrid,
    tables::{Profile, ProfileMirror},
};
use bad_econ_compute::Device;
use bad_econ_core::world::TableStore;
use bad_econ_domain::{Actor, ActorKind, ActorRows, Good, Scenario, enterprise::ExpansionPolicy};
use std::ops::Range;

#[derive(Clone, Copy)]
pub struct ProfileSource<'a> {
    pub scenario: &'a Scenario,
    pub actors: &'a ActorRows,
}

impl ProfileSource<'_> {
    pub fn table(&self, device: &Device) -> TableStore {
        self.rows(device, 0..self.actors.len())
    }

    pub fn rows(&self, device: &Device, rows: Range<usize>) -> TableStore {
        let rows = rows.map(|row| row as u32).collect::<Vec<_>>();
        TableStore::written::<Profile, ProfileMirror>(device, rows.len(), |profiles| {
            self.describe(profiles, &rows);
        })
    }

    fn described(&self, rows: &[u32]) -> impl Iterator<Item = Actor> {
        rows.iter().map(|&row| self.actors.at(row as usize))
    }

    pub fn place(&self, profiles: &mut ProfileMirror, rows: &[u32]) {
        let config = self.scenario.config();
        let trading = SpatialGrid::market(config);
        let land = SpatialGrid::query(config);
        let patches = SpatialGrid::patches(config.map_size);
        profiles.fill_x(self.described(rows).map(|actor| actor.position.x));
        profiles.fill_y(self.described(rows).map(|actor| actor.position.y));
        profiles.fill_trade_cell(
            self.described(rows)
                .map(|actor| actor.kind.is_firm().then(|| trading.cell(actor.position))),
        );
        profiles.fill_patch(
            self.described(rows)
                .map(|actor| actor.kind.is_firm().then(|| patches.cell(actor.position))),
        );
        profiles.fill_land_cell(self.described(rows).map(|actor| land.cell(actor.position)));
    }

    pub fn describe(&self, profiles: &mut ProfileMirror, rows: &[u32]) {
        let Self { scenario, actors } = *self;
        let config = scenario.config();
        let interest = |actor: Actor| {
            config
                .entrepreneurship
                .interest(config.seed, actor.identity)
        };
        let draw =
            |actor: Actor| ExpansionPolicy::draw(config.seed, actors.at(actor.owner.0).identity);
        self.place(profiles, rows);
        profiles.fill_kind(self.described(rows).map(|actor| actor.kind.into()));
        profiles.fill_owner(self.described(rows).map(|actor| actor.owner.word()));
        profiles.fill_capacity(self.described(rows).map(|actor| actor.capacity));
        profiles.fill_geographic_capacity(
            self.described(rows)
                .map(|actor| scenario.geographic_capacity(&actor)),
        );
        profiles.fill_entrepreneurial_interest(
            self.described(rows).map(|actor| interest(actor) as u32),
        );
        profiles.fill_expansion_draw(self.described(rows).map(draw));
        profiles.fill_woodland(self.described(rows).map(|actor| {
            actor.kind == ActorKind::Firm(Good::Grain)
                && scenario.has_resource(Good::Wood, actor.position)
        }));
    }
}
