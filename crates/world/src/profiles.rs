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

    fn described(&self, rows: &[u32]) -> Vec<Actor> {
        rows.iter()
            .map(|&row| self.actors.at(row as usize))
            .collect()
    }

    pub fn relocate(&self, profiles: &mut ProfileMirror, rows: &[u32]) {
        let positions = || rows.iter().map(|&row| self.actors.position(row as usize));
        profiles.fill_x(positions().map(|position| position.x));
        profiles.fill_y(positions().map(|position| position.y));
    }

    pub fn place(&self, profiles: &mut ProfileMirror, rows: &[u32]) {
        self.settle(profiles, &self.described(rows));
    }

    fn settle(&self, profiles: &mut ProfileMirror, described: &[Actor]) {
        let config = self.scenario.config();
        let trading = SpatialGrid::market(config);
        let patches = SpatialGrid::patches(config.map_size);
        profiles.fill_x(described.iter().map(|actor| actor.position.x));
        profiles.fill_y(described.iter().map(|actor| actor.position.y));
        profiles.fill_trade_cell(
            described
                .iter()
                .map(|actor| actor.kind.is_firm().then(|| trading.cell(actor.position))),
        );
        profiles.fill_patch(
            described
                .iter()
                .map(|actor| actor.kind.is_firm().then(|| patches.cell(actor.position))),
        );
    }

    pub fn describe(&self, profiles: &mut ProfileMirror, rows: &[u32]) {
        let config = self.scenario.config();
        let described = self.described(rows);
        let actors = || described.iter();
        let interest = |actor: &Actor| {
            config
                .entrepreneurship
                .interest(config.seed, actor.identity)
        };
        let draw = |actor: &Actor| {
            ExpansionPolicy::draw(config.seed, self.actors.at(actor.owner.0).identity)
        };
        self.settle(profiles, &described);
        profiles.fill_identity(actors().map(|actor| actor.identity.0));
        profiles.fill_kind(actors().map(|actor| actor.kind.into()));
        profiles.fill_owner(actors().map(|actor| actor.owner.word()));
        profiles.fill_capacity(actors().map(|actor| actor.capacity));
        profiles.fill_establishments(actors().map(|actor| actor.establishments.open));
        profiles.fill_geographic_capacity(
            actors().map(|actor| self.scenario.geographic_capacity(actor)),
        );
        profiles.fill_opening_capacity(actors().map(|actor| self.scenario.opening_capacity(actor)));
        profiles.fill_entrepreneurial_interest(actors().map(|actor| interest(actor) as u32));
        profiles.fill_expansion_draw(actors().map(draw));
        profiles.fill_woodland(actors().map(|actor| {
            actor.kind == ActorKind::Firm(Good::Grain)
                && self.scenario.has_resource(Good::Wood, actor.position)
        }));
    }
}
