use super::{
    Echoing, Extent, Form, LaneMode, Lanes, Place, PlaceExpand, StreamBindings, System, SystemSpec,
    Unit, Walk,
};
use crate::{
    filter::ActiveInput,
    near::NearInput,
    stream::StreamInput,
    table::{Extents, PastInputExpand, TableInput},
};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{Arguments, Cast, MembersExpand, SpecKey, Standings, SystemBody, SystemHandle},
};
use cubecl::{frontend::branch::if_expand, prelude::*};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Scheduled<S> {
    system: S,
    standings: Standings,
    name: &'static str,
    form: Form,
    extent: Extent,
    filter: Option<&'static str>,
    walk: Walk,
    keys: u32,
    lanes: Lanes,
    lane_mode: LaneMode,
    streams: StreamBindings,
}

#[cube]
fn over_rows(place: Place, rows: u32, #[comptime] keys: u32) -> Place {
    let mut place = place;
    if comptime!(keys == 1) {
        place.present = place.item < rows;
    } else {
        place.row = place.item / comptime!(keys);
        place.key = place.item % comptime!(keys);
        place.present = place.item < rows * comptime!(keys);
    }
    place
}

#[cube]
fn over_active(place: Place, active: &ActiveInput, #[comptime] keys: u32) -> Place {
    let mut place = over_rows(place, active.count(), comptime!(keys));
    if place.present {
        let row = active.row(place.row);
        place.item = row * comptime!(keys) + place.key;
        place.row = row;
    }
    place
}

#[cube]
fn through_space(place: Place, rows: u32, near: &NearInput) -> Place {
    let mut place = place;
    place.present = place.item < rows;
    let row = near.settled(place.item);
    place.item = row;
    place.row = row;
    place
}

#[cube]
fn over_records(place: Place, stream: &StreamInput, counts: &Words) -> Place {
    let mut place = place;
    place.row = stream.base + place.item;
    place.present = place.item < counts.get(stream.count_word);
    place
}

impl<S: System> Scheduled<S> {
    fn place(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) -> PlaceExpand {
        let place = Place::__expand_of(scope, members, self.lanes.under(self.lane_mode));
        let active = self.filter.filter(|name| arguments.holds(name));
        match (self.extent, active, self.walk) {
            (Extent::Rows { .. }, Some(filter), _) => over_active::expand(
                scope,
                place,
                &arguments.read::<ActiveInput>(filter),
                self.keys,
            ),
            (Extent::Rows { table, .. }, None, Walk::ThroughSpace(survey)) => {
                through_space::expand(
                    scope,
                    place,
                    arguments.read::<TableInput>(table).rows,
                    &arguments.read::<NearInput>(&survey.label()),
                )
            }
            (Extent::Rows { table, .. }, None, Walk::InOrder) => over_rows::expand(
                scope,
                place,
                arguments.read::<TableInput>(table).rows,
                self.keys,
            ),
            (Extent::Records { .. }, ..) => over_records::expand(
                scope,
                place,
                &arguments.read::<StreamInput>(self.streams.input()),
                &arguments.read::<Words>("counts"),
            ),
            (Extent::Listed { list }, ..) => over_rows::expand(
                scope,
                place,
                arguments.read::<StreamInput>(list).capacity,
                self.keys,
            ),
            (Extent::Dispatched, ..) => place,
        }
    }

    fn expand_at(&self, scope: &Scope, arguments: &Arguments, place: PlaceExpand) {
        let spec = SystemSpec::under(&self.system, &self.standings);
        Unit {
            scope,
            arguments,
            streams: &self.streams,
            place,
            lane_mode: self.lane_mode,
            spec: &spec,
        }
        .expand(&self.system);
        match (spec.echoing(), self.extent) {
            (Echoing::EveryRow, Extent::Rows { table, .. }) => {
                PastInputExpand::echo(scope, arguments, table, &spec, place.row);
            }
            _ => {}
        }
    }
}

impl<S: System> SystemBody for Scheduled<S> {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        let place = self.place(scope, arguments, members);
        match self.form {
            Form::Threads => self.expand_at(scope, arguments, place),
            Form::Rows => if_expand(scope, place.present, false, |scope| {
                self.expand_at(scope, arguments, place)
            }),
        }
    }

    fn label(&self) -> &'static str {
        self.name
    }
}

#[derive(Clone, Debug)]
pub struct SystemInstance {
    pub(crate) shader: Option<bad_econ_compute::system::shader::RowShader>,
    pub(crate) work: &'static [bad_econ_compute::system::QueryWork],
    pub key: SpecKey,
    pub standings: Standings,
    pub spec: Arc<SystemSpec>,
    pub keys: u32,
    pub(crate) lane_mode: LaneMode,
    pub streams: StreamBindings,
    pub handle: SystemHandle,
}

impl SystemInstance {
    pub fn cast(&self) -> Cast {
        Cast {
            key: self.key,
            spec: self.spec.clone(),
        }
    }

    pub fn new<S: System>(
        system: S,
        standings: Standings,
        extents: &Extents,
        lane_mode: LaneMode,
        streams: StreamBindings,
    ) -> Self {
        let spec = SystemSpec::under(&system, &standings);
        let keys = match spec.extent {
            Extent::Rows { keys, .. } => extents.count(keys),
            Extent::Records { .. } | Extent::Listed { .. } | Extent::Dispatched => 1,
        };
        let handle = SystemHandle::new(Scheduled {
            system,
            standings: standings.clone(),
            name: spec.name,
            form: spec.form,
            extent: spec.extent,
            filter: spec.filter.as_ref().map(|filter| filter.name).or_else(|| {
                spec.tracing
                    .rule()?
                    .derived
                    .map(|_| crate::filter::DERIVED_ROWS)
            }),
            walk: spec.walk(),
            keys,
            lanes: spec.lanes,
            lane_mode,
            streams: streams.clone(),
        });
        Self {
            shader: S::ROW_SHADER,
            work: S::QUERY_WORK,
            key: SpecKey::of::<S>(&standings),
            standings,
            spec,
            keys,
            lane_mode,
            streams,
            handle,
        }
    }
}
