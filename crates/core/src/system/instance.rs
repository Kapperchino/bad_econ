use super::{
    ConfigId, Extent, Form, LaneMode, Lanes, Place, PlaceExpand, System, SystemSpec, Unit,
    unit::Spread,
};
use crate::{
    kernel::{Arguments, Stage, SystemBody, SystemHandle},
    stream::StreamInput,
    table::{Extents, TableInput},
};
use bad_econ_compute::{
    Device,
    storage::tiles::Words,
    system::{Binder, Members, MembersExpand, PartitioningExpand, Tiling},
};
use cubecl::{frontend::branch::if_expand, prelude::*};
use std::{
    any::TypeId,
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StreamBinding {
    pub record: &'static str,
    pub label: Arc<str>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StreamBindings {
    pub input: Option<StreamBinding>,
    pub emitted: Vec<StreamBinding>,
}

impl StreamBindings {
    pub fn input(&self) -> &str {
        self.input
            .as_ref()
            .map(|binding| binding.label.as_ref())
            .expect("the system reads no stream")
    }

    pub fn emitted(&self, record: &str) -> &str {
        self.emitted
            .iter()
            .find(|binding| binding.record == record)
            .map(|binding| binding.label.as_ref())
            .unwrap_or_else(|| panic!("the system emits no {record}"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Scheduled<S> {
    system: S,
    name: &'static str,
    form: Form,
    extent: Extent,
    keys: u32,
    lanes: Lanes,
    lane_mode: LaneMode,
    streams: StreamBindings,
    discovery: Option<u32>,
}

#[cube]
fn spread(members: &Members, #[comptime] lanes: Lanes) -> Place {
    let item = match comptime!(lanes) {
        Lanes::Single => members.item,
        _ => members.group,
    };
    Place {
        thread: members.item,
        item,
        row: item,
        key: 0u32,
        lane: members.unit,
        width: members.width,
        group: members.group,
        present: true,
    }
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
fn over_records(place: Place, stream: &StreamInput, counts: &Words) -> Place {
    let mut place = place;
    place.row = stream.base + place.item;
    place.present = place.item < counts.get(stream.count_word);
    place
}

impl<S: System> Scheduled<S> {
    fn place(&self, scope: &Scope, arguments: &Arguments, members: &MembersExpand) -> PlaceExpand {
        let place = spread::expand(scope, members, self.lanes);
        match self.extent {
            Extent::Rows { table, .. } => over_rows::expand(
                scope,
                place,
                arguments.read::<TableInput>(table).rows,
                self.keys,
            ),
            Extent::Records { .. } => over_records::expand(
                scope,
                place,
                &arguments.read::<StreamInput>(self.streams.input()),
                &arguments.read::<Words>("counts"),
            ),
            Extent::Dispatched => place,
        }
    }

    fn expand_at(&self, scope: &Scope, arguments: &Arguments, spread: Spread<'_>) {
        let spec = shared_spec(&self.system);
        super::declared::expanding(&spec, || {
            self.system.expand(&Unit {
                scope,
                arguments,
                streams: &self.streams,
                spread,
                lane_mode: self.lane_mode,
                spec: &spec,
            })
        });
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

    fn expand_whole(&self, scope: &Scope, arguments: &Arguments, space: &PartitioningExpand) {
        self.expand_at(scope, arguments, Spread::Whole(space));
    }
}

fn shared_spec<S: System>(system: &S) -> Arc<SystemSpec> {
    static SPECS: RwLock<BTreeMap<TypeId, Arc<SystemSpec>>> = RwLock::new(BTreeMap::new());
    const { assert!(size_of::<S>() == 0, "a system carries no state") };
    let kind = TypeId::of::<S>();
    let known = SPECS.read().expect("system specs").get(&kind).cloned();
    known.unwrap_or_else(|| {
        SPECS
            .write()
            .expect("system specs")
            .entry(kind)
            .or_insert_with(|| Arc::new(system.spec()))
            .clone()
    })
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
    pub fn new<S: System>(
        system: S,
        extents: &Extents,
        lane_mode: LaneMode,
        streams: StreamBindings,
    ) -> Self {
        let spec = shared_spec(&system);
        let keys = match spec.extent {
            Extent::Rows { keys, .. } => extents.count(keys),
            Extent::Records { .. } | Extent::Dispatched => 1,
        };
        let handle = SystemHandle::new(Scheduled {
            system,
            name: spec.name,
            form: spec.form,
            extent: spec.extent,
            keys,
            lanes: spec.lanes,
            lane_mode,
            streams: streams.clone(),
            discovery: super::declared::discovery_session(),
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

pub fn dispatch<S: System, C: LaunchArg>(
    device: &Device,
    system: S,
    tiling: Tiling,
    input: impl FnOnce(&Binder<'_>) -> C::RuntimeArg,
) where
    C::RuntimeArg: 'static,
{
    let instance = SystemInstance::new(
        system,
        &Extents::default(),
        LaneMode::Shared,
        StreamBindings::default(),
    );
    let whole = instance.spec.form == Form::Raw;
    let stage = Stage::new([instance.handle]);
    let bind = |binder: &Binder<'_>| vec![ConfigId::argument::<C>(input(binder))];
    match whole {
        true => stage.launch_whole(device, tiling, bind),
        false => stage.launch_threads(device, tiling, bind),
    }
}
