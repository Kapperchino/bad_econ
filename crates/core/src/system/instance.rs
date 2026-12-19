use super::{
    Extent, Form, LaneMode, Lanes, Place, PlaceExpand, Spread, StreamBindings, System, SystemSpec,
    Unit,
};
use crate::{
    filter::ActiveInput,
    stream::StreamInput,
    table::{Extents, TableInput},
};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{
        Arguments, Cast, MembersExpand, PartitioningExpand, SystemBody, SystemHandle,
        discovery_session,
    },
};
use cubecl::{frontend::branch::if_expand, prelude::*};
use std::{any::TypeId, sync::Arc};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Scheduled<S> {
    system: S,
    name: &'static str,
    form: Form,
    extent: Extent,
    filter: Option<&'static str>,
    keys: u32,
    lanes: Lanes,
    lane_mode: LaneMode,
    streams: StreamBindings,
    discovery: Option<u32>,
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
fn over_active(place: Place, active: &ActiveInput) -> Place {
    let mut place = place;
    place.present = place.item < active.count();
    let row = active.row(place.item);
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
        match (self.extent, self.filter) {
            (Extent::Rows { .. }, Some(filter)) => {
                over_active::expand(scope, place, &arguments.read::<ActiveInput>(filter))
            }
            (Extent::Rows { table, .. }, None) => over_rows::expand(
                scope,
                place,
                arguments.read::<TableInput>(table).rows,
                self.keys,
            ),
            (Extent::Records { .. }, _) => over_records::expand(
                scope,
                place,
                &arguments.read::<StreamInput>(self.streams.input()),
                &arguments.read::<Words>("counts"),
            ),
            (Extent::Dispatched, _) => place,
        }
    }

    fn expand_at(&self, scope: &Scope, arguments: &Arguments, spread: Spread<'_>) {
        Unit {
            scope,
            arguments,
            streams: &self.streams,
            spread,
            lane_mode: self.lane_mode,
            spec: &SystemSpec::shared(&self.system),
        }
        .expand(&self.system);
    }
}

impl<S: System> SystemBody for Scheduled<S> {
    fn expand(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) {
        let place = self.place(scope, arguments, members);
        match self.form {
            Form::Raw | Form::Threads => self.expand_at(scope, arguments, Spread::Thread(place)),
            Form::Rows => if_expand(scope, place.present, |scope| {
                self.expand_at(scope, arguments, Spread::Thread(place))
            }),
        }
    }

    fn label(&self) -> &'static str {
        self.name
    }

    fn expand_whole(&self, scope: &Scope, arguments: &Arguments, space: &PartitioningExpand) {
        self.expand_at(scope, arguments, Spread::Whole(space));
    }
}

#[derive(Clone, Debug)]
pub struct SystemInstance {
    pub kind: TypeId,
    pub spec: Arc<SystemSpec>,
    pub keys: u32,
    pub streams: StreamBindings,
    pub handle: SystemHandle,
}

impl SystemInstance {
    pub fn cast(&self) -> Cast {
        Cast {
            kind: self.kind,
            spec: self.spec.clone(),
        }
    }

    pub fn new<S: System>(
        system: S,
        extents: &Extents,
        lane_mode: LaneMode,
        streams: StreamBindings,
    ) -> Self {
        let spec = SystemSpec::shared(&system);
        let keys = match spec.extent {
            Extent::Rows { keys, .. } => extents.count(keys),
            Extent::Records { .. } | Extent::Dispatched => 1,
        };
        let handle = SystemHandle::new(Scheduled {
            system,
            name: spec.name,
            form: spec.form,
            extent: spec.extent,
            filter: spec.filter.as_ref().map(|filter| filter.name),
            keys,
            lanes: spec.lanes,
            lane_mode,
            streams: streams.clone(),
            discovery: discovery_session(),
        });
        Self {
            kind: TypeId::of::<S>(),
            spec,
            keys,
            streams,
            handle,
        }
    }
}
