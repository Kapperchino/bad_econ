use super::*;
use crate::simulation::enterprise::HouseholdFormation;
use crate::simulation::system::{AsBufferArg, Kernel};

word_layout!(
    struct FormationRecord {
        parent: u32 => PARENT,
        household: u32 => HOUSEHOLD,
        person: TickLayout => PERSON,
    }
);

impl From<&HouseholdFormation> for FormationRecord {
    fn from(formation: &HouseholdFormation) -> Self {
        Self {
            parent: formation.parent as u32,
            household: formation.household as u32,
            person: formation.person.into(),
        }
    }
}

impl DemographyRuntime {
    pub(in crate::simulation) fn form_households(
        &self,
        device: &Device,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        match self.model() {
            PopulationModel::Cohorts => {
                let mut grown = self.clone();
                grown.extend_firms(device, actors);
                Ok(grown)
            }
            PopulationModel::Individuals => {
                self.form_individual_households(device, formations, actors)
            }
        }
    }

    fn form_individual_households(
        &self,
        device: &Device,
        formations: &[HouseholdFormation],
        actors: usize,
    ) -> Result<Self> {
        let required =
            (self.count.max(1) * PersonLayout::WORDS * 2 + actors * 3) as u64 * WORD_BYTES as u64;
        device.admit("household formation", required)?;
        let mut resized = self.range_counts.clone();
        resized.resize(actors, 0);
        let range_counts = formations
            .iter()
            .try_fold(resized, |mut counts, formation| {
                counts[formation.parent] = counts[formation.parent]
                    .checked_sub(1)
                    .context("household formation requires a person")?;
                counts[formation.household] = 1;
                anyhow::Ok(counts)
            })?;
        let ranges = HouseholdRange::contiguous(&range_counts);
        let mut records = formations
            .iter()
            .map(FormationRecord::from)
            .collect::<Vec<_>>();
        records.sort_by_key(|record| record.parent);
        let records = device.tensor(bytemuck::cast_slice(&records));
        let faults = device.tensor(&[0]);
        let next = self.successor(
            device,
            self.count,
            device.tensor(bytemuck::cast_slice(&ranges)),
            range_counts,
            device.tensor(&vec![0; actors]),
            PersonSnapshot::Dirty,
        );
        HouseholdFormationSystem::launch_elements(
            device,
            self.range_counts.len(),
            FormationInputLaunch {
                source: self.people.buffer_arg(),
                target: next.people.buffer_arg(),
                previous: self.ranges.buffer_arg(),
                ranges: next.ranges.buffer_arg(),
                formations: records.into_buffer_arg(),
                faults: faults.buffer_arg(),
            },
        );
        match device.read(&faults)?[0] {
            0 => Ok(next),
            _ => Err(anyhow::anyhow!(
                "household formation requires a living household member"
            )),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct FormationInput {
    source: Box<[u32]>,
    target: Box<[u32]>,
    previous: Box<[u32]>,
    ranges: Box<[u32]>,
    formations: Box<[u32]>,
    faults: Box<[Atomic<u32>]>,
}

struct HouseholdFormationSystem;

#[cube]
impl Kernel for HouseholdFormationSystem {
    type Input = FormationInput;

    fn execute(mut input: FormationInput) {
        let household = ABSOLUTE_POS;
        if household < input.previous.len() / HouseholdRange::WORDS {
            let mut low = 0usize;
            let mut high = input.formations.len() / FormationRecord::WORDS;
            while low < high {
                let middle = (low + high) / 2;
                let preceding = (input.formations
                    [middle * FormationRecord::WORDS + FormationRecord::PARENT]
                    as usize)
                    < household;
                low = select(preceding, middle + 1, low);
                high = select(preceding, high, middle);
            }
            let record = min(low, input.formations.len() / FormationRecord::WORDS - 1)
                * FormationRecord::WORDS;
            let destination = select(
                input.formations[record + FormationRecord::PARENT] as usize == household,
                input.formations[record + FormationRecord::HOUSEHOLD] as usize,
                household,
            );
            let person_low = input.formations[record + FormationRecord::PERSON + TickLayout::LOW];
            let person_high = input.formations[record + FormationRecord::PERSON + TickLayout::HIGH];
            let start =
                input.previous[household * HouseholdRange::WORDS + HouseholdRange::START] as usize;
            let count =
                input.previous[household * HouseholdRange::WORDS + HouseholdRange::COUNT] as usize;
            let mut retained = 0usize;
            let mut moved = 0usize;
            for member in 0..count {
                let source = (start + member) * PersonLayout::WORDS;
                let selected = destination != household
                    && input.source[source + PersonLayout::IDENTITY + TickLayout::LOW]
                        == person_low
                    && input.source[source + PersonLayout::IDENTITY + TickLayout::HIGH]
                        == person_high;
                let owner = select(selected, destination, household);
                let offset = select(selected, 0, retained);
                let target = (input.ranges[owner * HouseholdRange::WORDS + HouseholdRange::START]
                    as usize
                    + offset)
                    * PersonLayout::WORDS;
                let valid = input.ranges[owner * HouseholdRange::WORDS + HouseholdRange::COUNT]
                    as usize
                    > offset;
                if valid {
                    #[unroll]
                    for word in 0..PersonLayout::WORDS {
                        input.target[target + word] = input.source[source + word];
                    }
                    input.target[target + PersonLayout::HOUSEHOLD] = owner as u32;
                }
                if !valid || (selected && input.source[source + PersonLayout::CAUSE] != LIVING) {
                    input.faults[0].fetch_or(1);
                }
                retained += usize::cast_from(!selected);
                moved += usize::cast_from(selected);
            }
            if moved != usize::cast_from(destination != household) {
                input.faults[0].fetch_or(1);
            }
        }
    }
}
