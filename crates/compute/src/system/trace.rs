use super::{
    Access, AccessScope, Arguments, ColumnId, FaultId, Glimpse, Grasp, LaneMode, Place, Reach,
    StandIn, Standpoint, StreamBindings, System, SystemParam, SystemSpec, Touch, Unit, View,
    argument::scratch_settings, declared::watching, program::thread_members,
};
use crate::memo::Memo;
use cubecl::prelude::*;
use std::any::TypeId;

const TRACE_WIDTH: u32 = 64;

#[derive(Clone, Debug)]
pub enum StandIns {
    Known(Vec<StandIn>),
    Unknown,
}

impl StandIns {
    pub fn joined(self, other: Self) -> Self {
        match (self, other) {
            (Self::Known(mut known), Self::Known(more)) => {
                more.into_iter().for_each(|stand_in| {
                    if known.iter().all(|held| held.key() != stand_in.key()) {
                        known.push(stand_in);
                    }
                });
                Self::Known(known)
            }
            _ => Self::Unknown,
        }
    }
}

pub struct Exposure {
    stand_ins: StandIns,
    opened: &'static [&'static str],
    loose: &'static [&'static str],
    untraced: AccessScope,
}

impl Exposure {
    pub fn of<P: SystemParam>(grasp: Grasp) -> Self {
        let opened = match P::VIEW {
            View::Typed | View::Own => P::TABLES,
            View::Raw => &[],
        };
        Self {
            stand_ins: P::stand_ins(),
            opened,
            loose: P::VIEW.untraced(grasp).loose(P::LOOSE),
            untraced: match opened {
                [] => AccessScope::Listed,
                _ => P::VIEW.untraced(grasp),
            },
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    glimpses: Vec<Glimpse>,
    faults: Vec<FaultId>,
}

impl Trace {
    pub(super) fn saw(&mut self, glimpse: Glimpse) {
        if !self.glimpses.contains(&glimpse) {
            self.glimpses.push(glimpse);
        }
    }

    pub(super) fn raises(&mut self, fault: FaultId) {
        if !self.faults.contains(&fault) {
            self.faults.push(fault);
        }
    }

    fn of<S: System>(system: &S, declared: &SystemSpec, stand_ins: &[StandIn]) -> Self {
        let mut builder = KernelBuilder::new(scratch_settings());
        let arguments = Arguments::standing(stand_ins, &mut builder);
        let scope = &builder.scope;
        let members = thread_members::expand(scope, TRACE_WIDTH);
        let unit = Unit {
            scope,
            arguments: &arguments,
            streams: &StreamBindings::named(declared),
            place: Place::__expand_of(scope, &members, declared.lanes.under(LaneMode::Shared)),
            lane_mode: LaneMode::Shared,
            spec: declared,
        };
        watching(|| system.expand(&unit))
    }

    fn seen(&self, access: Access) -> impl Iterator<Item = &Glimpse> {
        self.glimpses
            .iter()
            .filter(move |glimpse| glimpse.access == access)
    }

    fn touches<'a>(&self, glimpses: impl Iterator<Item = &'a Glimpse>) -> Vec<Touch> {
        glimpses.fold(Vec::<Touch>::new(), |mut touches, glimpse| {
            let reach = match glimpse.standpoint {
                Standpoint::Own => Reach::Own,
                Standpoint::Claimed | Standpoint::Viewed => Reach::Any,
            };
            match touches
                .iter_mut()
                .find(|touch| touch.column == glimpse.column)
            {
                Some(touch) => touch.reach = touch.reach.widened(reach),
                None => touches.push(Touch {
                    column: glimpse.column,
                    reach,
                }),
            }
            touches
        })
    }

    fn writes(&self, column: ColumnId) -> bool {
        self.seen(Access::Write)
            .any(|glimpse| glimpse.column == column)
    }

    fn consulted(&self) -> Vec<Touch> {
        self.touches(self.seen(Access::Read).filter(|glimpse| {
            glimpse.standpoint == Standpoint::Viewed || !self.writes(glimpse.column)
        }))
    }

    fn contested(&self) -> Vec<ColumnId> {
        self.seen(Access::Read)
            .filter(|glimpse| {
                glimpse.standpoint == Standpoint::Viewed && self.writes(glimpse.column)
            })
            .map(|glimpse| glimpse.column)
            .collect()
    }

    fn completed(&self, declared: SystemSpec) -> SystemSpec {
        SystemSpec {
            reads: self.consulted(),
            writes: [self.touches(self.seen(Access::Write)), declared.writes].concat(),
            past: self.contested(),
            faults: self.faults.clone(),
            ..declared
        }
    }
}

pub fn traced<S: System>(
    system: &S,
    declared: SystemSpec,
    exposures: impl IntoIterator<Item = Exposure>,
) -> SystemSpec {
    static TRACES: Memo<TypeId, Trace> = Memo::new();
    let exposures = exposures.into_iter().collect::<Vec<_>>();
    let untraced = SystemSpec {
        scope: exposures.iter().fold(declared.scope, |scope, exposure| {
            scope.max(exposure.untraced)
        }),
        opened: exposures
            .iter()
            .flat_map(|exposure| exposure.opened.iter().copied())
            .collect(),
        loose: exposures
            .iter()
            .flat_map(|exposure| exposure.loose.iter().copied())
            .collect(),
        ..declared.clone()
    };
    let known = exposures
        .into_iter()
        .map(|exposure| exposure.stand_ins)
        .fold(StandIns::Known(Vec::new()), StandIns::joined);
    match known {
        StandIns::Unknown => untraced,
        StandIns::Known(stand_ins) => {
            let trace = TRACES.get(TypeId::of::<S>(), || {
                Trace::of(system, &declared, &stand_ins)
            });
            trace.completed(declared)
        }
    }
}
