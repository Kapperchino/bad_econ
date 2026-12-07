use super::tiles::*;
use super::*;
use crate::simulation::enterprise::HouseholdFormation;
use crate::simulation::storage::tiles::{CellMut, Row, Words};
use crate::simulation::storage::words::*;
use crate::simulation::system::{AsBufferArg, HOUSEHOLD, Kernel, PEOPLE, Partitioning, RANGE_WORD};
use cubecl::tile::TileTensor;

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
        match self.model {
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
        let households = self.range_counts.len();
        let faults = device.tensor(&vec![0; households.max(1)]);
        let next = self.successor(
            device,
            self.count,
            device.tensor(bytemuck::cast_slice(&ranges)),
            range_counts,
            device.tensor(&vec![0; actors]),
            PersonSnapshot::Dirty,
        );
        let people = self.people.meta.num_elements();
        HouseholdFormationSystem::launch_tiled(
            device,
            Tiling::over(HOUSEHOLD, actors.max(households), device.workgroup)
                .axis(RANGE_WORD, HouseholdRange::WORDS)
                .axis(PEOPLE, people),
            |binder| FormationInputLaunch {
                source: binder.bind(&self.people, &[PEOPLE], &[people]),
                target: binder.bind(&next.people, &[PEOPLE], &[people]),
                previous: self.bind_ranges(binder),
                ranges: next.bind_ranges(binder),
                formations: records.buffer_arg(),
                faults: binder.bind(&faults, &[HOUSEHOLD], &[households]),
                count: households as u32,
                formations_count: formations.len() as u32,
            },
        );
        match device
            .read_range(&faults, 0, households)?
            .into_iter()
            .fold(0, |bits, word| bits | word)
        {
            0 => Ok(next),
            _ => Err(anyhow::anyhow!(
                "household formation requires a living household member"
            )),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct FormationInput {
    source: TileTensor<'static>,
    target: TileTensor<'static>,
    previous: TileTensor<'static>,
    ranges: TileTensor<'static>,
    formations: Words,
    faults: TileTensor<'static>,
    count: u32,
    formations_count: u32,
}

struct HouseholdFormationSystem;

#[derive(CubeType)]
struct Formation {
    parent: u32,
    household: u32,
    person: Ticks,
}

#[cube]
impl Formation {
    fn of(records: &Words, count: u32, household: u32) -> Formation {
        let mut low = 0u32;
        let mut high = count;
        while low < high {
            let middle = (low + high) / 2;
            let preceding = records.get(
                middle * comptime!(FormationRecord::WORDS as u32)
                    + comptime!(FormationRecord::PARENT as u32),
            ) < household;
            low = select(preceding, middle + 1, low);
            high = select(preceding, high, middle);
        }
        let record = min(low, count - 1) * comptime!(FormationRecord::WORDS as u32);
        Formation {
            parent: records.get(record + comptime!(FormationRecord::PARENT as u32)),
            household: records.get(record + comptime!(FormationRecord::HOUSEHOLD as u32)),
            person: records.amount(record + comptime!(FormationRecord::PERSON as u32)),
        }
    }
}

#[cube]
impl Kernel for HouseholdFormationSystem {
    type Input = FormationInput;

    fn execute(mut input: FormationInput, space: &Partitioning) {
        let previous = input.previous.tile(space);
        let ranges = RangeTable::of(&input.ranges.tile(space));
        let records = input.formations;
        let source = People::of(&input.source.tile(space));
        let target = People::of(&input.target.tile_mut(space));
        let faults = input.faults.tile_mut(space);
        for group in space {
            for unit in &group {
                let household = unit.origin(HOUSEHOLD) as u32;
                if household < input.count {
                    let formation = Formation::of(&records, input.formations_count, household);
                    let destination = select(
                        formation.parent == household,
                        formation.household,
                        household,
                    );
                    let leaving = destination != household;
                    let span = Row::of(&previous.at(&unit), RANGE_WORD);
                    let start = span.number(HouseholdRange::START);
                    let mut retained = 0u32;
                    let mut moved = 0u32;
                    let mut fault = 0u32;
                    for member in 0..span.number(HouseholdRange::COUNT) {
                        let person = source.at(start + member);
                        let selected = leaving
                            && equal(person.amount(PersonLayout::IDENTITY), formation.person);
                        let owner = select(selected, destination, household);
                        let offset = select(selected, 0, retained);
                        let valid = ranges.count(owner) > offset;
                        if valid {
                            let mut copy = target.at(ranges.start(owner) + offset);
                            copy.copy_from(&person);
                            copy.set_number(PersonLayout::HOUSEHOLD, owner);
                        }
                        fault |= u32::cast_from(
                            !valid || (selected && person.number(PersonLayout::CAUSE) != LIVING),
                        );
                        retained += u32::cast_from(!selected);
                        moved += u32::cast_from(selected);
                    }
                    fault |= u32::cast_from(moved != u32::cast_from(leaving));
                    CellMut::of(faults.at(&unit)).set(fault);
                }
            }
        }
    }
}
