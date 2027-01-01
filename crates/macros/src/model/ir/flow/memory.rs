use super::super::{Call, Method};
use super::graph::Id;
use super::types::Data;
use std::collections::{BTreeMap, BTreeSet};
use syn::Ident;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Index {
    Constant(u64),
    Version(Id),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Segment {
    Field(String),
    Index(Index),
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Location {
    root: String,
    domain: String,
    path: Vec<Segment>,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Place(Vec<Location>);

impl Place {
    fn domain(ty: &Data) -> String {
        match ty {
            Data::Reference(inner) => Self::domain(inner),
            Data::Collection(series) => series.item.widened().describe(),
            _ => ty.widened().describe(),
        }
    }

    pub fn root(name: String, ty: &Data) -> Self {
        Self(vec![Location {
            root: name,
            domain: Self::domain(ty),
            path: Vec::new(),
        }])
    }

    pub fn joined<'a>(places: impl Iterator<Item = Option<&'a Self>>) -> Option<Self> {
        let mut locations = BTreeSet::new();
        for place in places {
            locations.extend(place?.0.iter().cloned());
        }
        (!locations.is_empty()).then(|| Self(locations.into_iter().collect()))
    }

    fn project(mut self, segment: Segment) -> Self {
        for location in &mut self.0 {
            location.path.push(segment.clone());
        }
        self
    }

    pub fn field(self, name: String) -> Self {
        self.project(Segment::Field(name))
    }

    pub fn index(self, id: Id, ty: &Data) -> Self {
        let index = ty
            .integer()
            .and_then(|n| n.constant())
            .map_or(Index::Version(id), Index::Constant);
        self.project(Segment::Index(index))
    }
}

impl Location {
    fn describe(&self) -> String {
        self.path.iter().fold(self.root.clone(), |mut text, part| {
            match part {
                Segment::Field(field) => {
                    text.push('.');
                    text.push_str(field);
                }
                Segment::Index(Index::Constant(n)) => text.push_str(&format!("[{n}]")),
                Segment::Index(Index::Version(_)) => text.push_str("[*]"),
            }
            text
        })
    }

    fn overlaps(&self, other: &Self) -> bool {
        let shared = self.root == other.root;
        let possible = self.domain == other.domain
            || self.domain == "unresolved"
            || other.domain == "unresolved";
        (shared || possible)
            && self
                .path
                .iter()
                .zip(&other.path)
                .all(|(a, b)| match (a, b) {
                    (Segment::Field(a), Segment::Field(b)) => a == b,
                    (Segment::Index(Index::Constant(a)), Segment::Index(Index::Constant(b))) => {
                        !shared || a == b
                    }
                    _ => true,
                })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Access {
    Read,
    Write,
}

#[derive(Default)]
pub(super) struct Memory {
    pub calls: BTreeSet<String>,
    pub resolved: BTreeSet<String>,
    pub effects: BTreeSet<&'static str>,
    pub reads: BTreeSet<String>,
    pub writes: BTreeSet<String>,
    pub escaping: BTreeSet<Id>,
    pub boundaries: BTreeSet<String>,
    accesses: BTreeSet<(Location, Access)>,
    pub conflicts: BTreeMap<String, BTreeSet<String>>,
}

impl Memory {
    pub fn boundary(&mut self, name: String, args: &[Id]) {
        self.effects.extend(["opaque", "read", "write", "fault"]);
        self.boundaries.insert(name);
        self.escaping.extend(args);
    }

    pub fn note(&mut self, place: Place, access: Access) {
        for location in place.0 {
            self.record(location, access);
        }
    }

    fn record(&mut self, place: Location, access: Access) {
        let name = place.describe();
        match access {
            Access::Read => {
                self.effects.insert("read");
                self.reads.insert(name.clone());
            }
            Access::Write => {
                self.effects.insert("write");
                self.writes.insert(name.clone());
            }
        }
        for (previous, mode) in &self.accesses {
            if (access == Access::Write || *mode == Access::Write)
                && previous != &place
                && place.overlaps(previous)
            {
                self.conflicts
                    .entry(previous.describe())
                    .or_default()
                    .insert(name.clone());
            }
        }
        self.accesses.insert((place, access));
    }

    pub fn call(&mut self, name: &Ident, args: &[Id]) {
        self.calls.insert(name.to_string());
        let effect = match name.to_string().as_str() {
            "transaction"
            | "batch_transaction"
            | "batch_lots"
            | "batch_lots_by"
            | "batch_transaction_by"
            | "transfer"
            | "claim"
            | "consume"
            | "produce" => "transaction",
            "schedule" | "cancel" | "emit" | "list" => "event",
            "spawn" | "despawn" => "lifecycle",
            "random" | "draw" | "draws" | "chance" | "sample" | "roll" => "random",
            "day" | "time" | "elapsed" | "event_deadline" => "clock",
            "require" | "reserve" => "transaction",
            "nearest" | "neighbors" | "in_region" | "nearby" | "payload" | "at" => "read",
            "collect" | "with_capacity" => "allocation",
            "setup" | "commit" | "once" | "sync" | "sync_units" | "sync_plane" => "synchronization",
            "set" | "insert" | "remove" | "push" | "send" | "post" => "write",
            "raise" | "check" | "fault" | "sum" | "scan" | "distribute" => "fault",
            "min" | "max" | "select" | "Some" | "None" | "index" | "row" => "scalar",
            _ if Method::of(name) != Method::Other => "iteration",
            _ if Call::of(name) == Call::Read => "read",
            _ => {
                self.boundary(format!("call {name}"), args);
                "call"
            }
        };
        if Method::of(name) != Method::Other {
            self.effects.insert("iteration");
        }
        if effect != "scalar" {
            self.effects.insert(effect);
        }
        if matches!(effect, "transaction" | "event" | "lifecycle" | "write") {
            self.effects.insert("write");
            self.escaping.extend(args);
        }
    }
}
