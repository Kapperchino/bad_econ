use bad_econ_domain::{ActorRows, Identity};
use std::ops::Index;

struct Resident {
    identity: Identity,
    row: usize,
}

pub(super) struct Residents(Vec<Resident>);

impl Residents {
    pub fn new(actors: &ActorRows) -> Self {
        let mut residents = actors
            .identities()
            .iter()
            .enumerate()
            .map(|(row, &identity)| Resident { identity, row })
            .collect::<Vec<_>>();
        residents.sort_by_key(|resident| resident.identity);
        Self(residents)
    }

    fn found(&self, identity: Identity) -> Option<&Resident> {
        self.0
            .binary_search_by_key(&identity, |resident| resident.identity)
            .ok()
            .map(|place| &self.0[place])
    }

    pub fn row(&self, identity: Identity) -> Option<usize> {
        self.found(identity).map(|resident| resident.row)
    }
}

impl Index<Identity> for Residents {
    type Output = usize;

    fn index(&self, identity: Identity) -> &usize {
        &self.found(identity).expect("known identity").row
    }
}
