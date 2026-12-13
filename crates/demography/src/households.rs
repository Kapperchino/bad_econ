use super::tables::*;
use super::*;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::storage::words::*;
use bad_econ_compute::system::Members;
use bad_econ_core::{system, system::Config};
use bad_econ_world::registry::HouseholdFormation;

word_layout!(
    pub(super) struct FormationRecord {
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
            person: formation.person.0.into(),
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct FormationInput {
    pub(super) source: People,
    pub(super) target: People,
    pub(super) previous: RangeTable,
    pub(super) ranges: RangeTable,
    pub(super) formations: Words,
    pub(super) faults: Words,
    pub(super) count: u32,
    pub(super) formations_count: u32,
}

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

#[system(threads)]
pub(super) fn split_households(mut input: Config<FormationInput>, members: Members) {
    let household = members.item;
    if household < input.value.count {
        let formation = Formation::of(
            &input.value.formations,
            input.value.formations_count,
            household,
        );
        let destination = select(
            formation.parent == household,
            formation.household,
            household,
        );
        let leaving = destination != household;
        let span = input.value.previous.span(household);
        let mut retained = 0u32;
        let mut moved = 0u32;
        let mut fault = 0u32;
        for member in 0..span.count {
            let person = input.value.source.at(span.start + member);
            let selected =
                leaving && equal(person.amount(PersonLayout::IDENTITY), formation.person);
            let owner = select(selected, destination, household);
            let offset = select(selected, 0, retained);
            let valid = input.value.ranges.count(owner) > offset;
            if valid {
                let mut copy = input
                    .value
                    .target
                    .at(input.value.ranges.start(owner) + offset);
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
        input.value.faults.set(household, fault);
    }
}
