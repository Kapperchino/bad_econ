use crate::{
    Simulation,
    registry::{
        self, RegistryPlan,
        commit::{commit_enterprises, newborn_count},
        entries::EntryGrowth,
        growth::commit_entries,
        records::PendingRecord,
        request::{HouseholdSplit, RequestKind, RequestWord},
        transitions::commit_registry,
    },
};
use anyhow::{Context, Result};
use bad_econ_compute::testing::device;
use bad_econ_compute::{
    MemoryBudget,
    gpu::tensor,
    storage::{flags::FaultFlags, layout::TICK_WORDS},
};
use bad_econ_core::{
    stream::StreamStore,
    table::{ColumnMarker, TableName},
    world::{TableStore, Version},
};
use bad_econ_domain::{demography::PersonIdentity, enterprise::OwnershipShare, *};
use bad_econ_economy::world::World;
use bad_econ_economy::{configuration::Configured, profiles::ProfileSource, spatial::FirmsByCell};
use bad_econ_enterprise::{
    companies::Site,
    management::{OwnedFirm, Owner},
    ownership::{Share, ShareMirror},
};
use bad_econ_world::tables::{Actor as ActorTable, Profile, Residence, Tenant, actor, residence};
use std::ops::Range;

fn write_births(simulation: &Simulation, births: &[u32]) {
    let column = simulation
        .world
        .table(Residence::NAME)
        .column(residence::birth::ID);
    simulation.world.device.write(&column, births);
}

fn registry_plan(gpu: &Simulation, records: &[PendingRecord]) -> Result<Option<RegistryPlan>> {
    let World {
        scenario, metadata, ..
    } = &gpu.world;
    RegistryPlan::new(scenario, metadata, &gpu.migrations, records, || {
        metadata.actors.clone_for_growth(0)
    })
}

fn entry_growth(gpu: &Simulation, records: &[PendingRecord]) -> Result<Option<EntryGrowth>> {
    let World {
        scenario, metadata, ..
    } = &gpu.world;
    EntryGrowth::new(scenario, metadata, &gpu.migrations, records, |additions| {
        metadata.actors.clone_for_growth(additions)
    })
}

pub(crate) struct Filed<'a> {
    requests: &'a [RequestWord],
    records: Vec<PendingRecord>,
    petitions: StreamStore,
}

impl<'a> Filed<'a> {
    fn new(gpu: &Simulation, requests: &'a [RequestWord], births: &[u32]) -> Result<Self> {
        let records = registry::records::from_dense(requests, births)?;
        Ok(Self {
            requests,
            petitions: PendingRecord::listed(&gpu.world.device, &records, requests.len()),
            records,
        })
    }

    pub fn requests(gpu: &Simulation, requests: &'a [RequestWord]) -> Result<Self> {
        Self::new(gpu, requests, &vec![0; requests.len()])
    }

    pub fn commit(&self, gpu: &mut Simulation) -> Result<()> {
        match entry_growth(gpu, &self.records)? {
            Some(growth) => commit_entries(gpu, growth, &self.records),
            None => {
                let plan = registry_plan(gpu, &self.records)?.context("supported transitions")?;
                commit_registry(gpu, plan, &self.records, self.petitions.clone())
            }
        }
    }

    fn rejected_without_memory(&self, gpu: &mut Simulation) -> Result<()> {
        let before = gpu.download()?;
        let budget = gpu.world.device.memory_budget;
        gpu.world.device.memory_budget = MemoryBudget::Fixed { bytes: 1 };
        assert!(self.commit(gpu).is_err());
        gpu.world.device.memory_budget = budget;
        assert_eq!(gpu.download()?, before);
        Ok(())
    }

    fn expected(&self, reference: &mut Simulation) -> Result<State> {
        let mut expected = reference.download()?;
        let World { scenario, .. } = &reference.world;
        let device = &reference.world.device;
        let people = reference
            .populace()
            .grow_births(device, &self.records, expected.next_identity)?
            .people(device, &expected.actors)?;
        replace_people_preserving_workers(&mut expected, people);
        expected.next_identity = expected
            .next_identity
            .advanced(newborn_count(&self.records))
            .context("identity capacity exhausted")?;
        bad_econ_enterprise::enter(&mut expected, scenario, self.requests)?;
        bad_econ_enterprise::transitions(&mut expected, scenario, self.requests)?;
        Ok(expected)
    }
}

pub(crate) fn observed(simulation: &mut Simulation) -> Result<()> {
    assert_eq!(simulation.observe()?, simulation.snapshot);
    Ok(())
}

fn advance_together(gpu: &mut Simulation, reference: &mut Simulation, case: &str) -> Result<()> {
    gpu.advance()?;
    reference.advance()?;
    assert!(gpu.download()? == reference.download()?, "{case}");
    assert_eq!(gpu.snapshot, reference.snapshot, "{case}");
    Ok(())
}

#[test]
fn gpu_firm_review_matches_a_full_rebuild() -> Result<()> {
    let scenario = Scenario::for_people(
        100_000,
        Detail {
            firms: GroupTarget::at_least_one(400),
            ..Detail::from(GroupTarget::at_least_one(400))
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut initial = scenario.initial()?;
    let mut bakeries = initial.actors.firm_indices().filter(|&row| {
        initial.actors.kind(row) == ActorKind::Firm(Good::Bread)
            && initial.get(Field::EnterpriseModel, row) == 0
    });
    let empty = bakeries.next().context("bakery")?;
    let bakery = bakeries
        .find(|&row| {
            initial.get(Field::PropertyRegion, row) == initial.get(Field::PropertyRegion, empty)
        })
        .context("second bakery")?;
    drop(bakeries);
    let closed = initial.actors.at(empty);
    initial.set(
        Field::EnterpriseStatus,
        empty,
        enterprise::EnterpriseState::Closed as u64,
    );
    initial.actors.set(
        empty,
        Actor {
            establishments: Establishments {
                open: 1,
                closed: closed.establishments.open - 1,
            },
            ..closed
        },
    );
    let firm = initial.actors.at(bakery);
    initial.set(Field::InstalledCapital, bakery, (1u64 << 34) + 1);
    initial.actors.set(
        bakery,
        Actor {
            capacity: firm.capacity * 3,
            ..firm
        },
    );
    for row in 0..scenario.population_rows() {
        initial.set(Field::BreadShop, row, bakery as u64 + 1);
    }
    let device = device(64)?;
    let mut gpu = Simulation::from_state(scenario.clone(), initial, device.clone())?;
    let before = gpu.download()?;
    let mergers = Mergers::of(&scenario, &before);
    assert!(!mergers.is_empty());
    let ledger = bad_econ_world::ledger::LedgerMap::of(&gpu.world, Version::Live)?;
    let sites = mergers.sites();
    let balances = ledger.site_values(&gpu.world, &sites)?;
    assert_eq!(balances.len(), sites.len() * scenario.layout().fields());
    for (at, &site) in sites.iter().enumerate() {
        for column in 0..scenario.layout().fields() {
            assert_eq!(
                balances.at(column * sites.len() + at),
                before.values.at(column * before.actors.len() + site),
                "site {site}, column {column}"
            );
        }
    }
    let settled = mergers.settled();
    let mut reference = Simulation::from_state(scenario, settled, device)?;
    registry::review::apply(&mut gpu)?;
    assert!(gpu.download()? == reference.download()?);
    assert_eq!(gpu.snapshot, reference.snapshot);
    advance_together(&mut gpu, &mut reference, "after firm review")
}

fn supply_materials(
    state: &mut State,
    receiver: usize,
    donors: Range<usize>,
    materials: [(Good, u64); 2],
) -> Result<()> {
    materials.into_iter().try_for_each(|(good, amount)| {
        let field = Field::inventory(good);
        let donor = donors
            .clone()
            .max_by_key(|&actor| state.get(field, actor))
            .context("material supplier")?;
        let kept = state
            .get(field, donor)
            .checked_sub(amount)
            .context("insufficient materials")?;
        state.set(field, donor, kept);
        state.set(field, receiver, state.get(field, receiver) + amount);
        Ok(())
    })
}

fn sole_share(household: Identity) -> Vec<OwnershipShare> {
    vec![OwnershipShare {
        household,
        units: 1_000_000,
    }]
}

struct WorkerReference {
    actor: usize,
    identity: PersonIdentity,
}

fn replace_people_preserving_workers(
    state: &mut State,
    people: Vec<bad_econ_domain::demography::Person>,
) {
    let workers = state
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind.is_household())
        .filter_map(|(index, actor)| {
            state
                .people
                .get(state.get(Field::Worker, index) as usize)
                .filter(|person| person.household == actor.identity)
                .map(|person| WorkerReference {
                    actor: index,
                    identity: person.identity,
                })
        })
        .collect::<Vec<_>>();
    let indices = people
        .iter()
        .enumerate()
        .map(|(index, person)| (person.identity, index as u64))
        .collect::<std::collections::HashMap<_, _>>();
    state.people = people;
    for worker in workers {
        if let Some(&index) = indices.get(&worker.identity) {
            state.set(Field::Worker, worker.actor, index);
        }
    }
}

fn estate_fixture(scenario: &Scenario, day: u64, deceased: &[usize]) -> Result<State> {
    use bad_econ_domain::demography::{DeathCause, LivingState};
    let mut state = scenario.initial()?;
    state.day = day;
    let mut living = vec![0; scenario.population_rows()];
    for person in &mut state.people {
        let Row(row) = scenario
            .row_of(person.household)
            .context("estate fixture household")?;
        if deceased.contains(&row) {
            person.state = LivingState::Deceased {
                day,
                cause: DeathCause::Background,
            }
        } else {
            living[row] += u64::from(matches!(person.state, LivingState::Living));
        }
    }
    for (row, count) in living.into_iter().enumerate() {
        state.set(Field::LivingMembers, row, count);
    }
    Ok(state)
}

#[test]
fn gpu_unclaimed_estates_resume_local_succession_and_dividends_after_restore() -> Result<()> {
    use bad_econ_domain::enterprise::EstateStatus;
    let mut config: ScenarioConfig =
        serde_json::from_str(include_str!("../../../../scenarios/property.json"))?;
    config.reserve = 0;
    config.distribution_rate = PerMille::WHOLE;
    config.shipment_speed = 500;
    let population = config.population.as_mut().context("property households")?;
    for (household, x) in population
        .households
        .iter_mut()
        .zip([499, 499, 300, 300, 250, 250, 500, 750])
    {
        household.position.x = x;
    }
    let scenario = Scenario::new(config)?;
    let mut initial = estate_fixture(&scenario, 29, &[0, 1])?;
    initial.set(Field::EstateSettled, 0, EstateStatus::Unclaimed as u64);
    initial.set(Field::ParentHousehold, 1, initial.actors.at(0).identity.0);
    let accounts = initial.actors.len();
    let shipment = initial
        .shipment_coordinate(Good::Bread, 0, scenario.layout(), 0)
        .0 as usize;
    let transit = (TRANSIT_FIELDS + Good::Bread as usize - 1) * accounts;
    initial.set(Field::Bread, 0, initial.get(Field::Bread, 0) - 1);
    initial.values.set(shipment, 1);
    initial.values.set(transit, 1);
    initial.set(Field::Transit, 0, 1);
    for firm in initial
        .actors
        .firm_indices()
        .filter(|&row| initial.actors.at(row).owner == Row(0))
        .collect::<Vec<_>>()
    {
        let cash = initial.get(Field::Cash, firm);
        initial.set(Field::BusinessOpeningCash, firm, cash / 2);
        initial.set(Field::BusinessClosingCash, firm, cash);
    }
    let mut original = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)
        .context("loading unclaimed estates")?;
    let mut replay = Simulation::from_checkpoint(original.checkpoint()?, device(64)?)
        .context("restoring unclaimed estates")?;
    commit_enterprises(&mut original)?;
    commit_enterprises(&mut replay)?;
    observed(&mut original)?;
    observed(&mut replay)?;
    let waiting = original.download()?;
    assert_eq!(
        waiting.get(Field::EstateSettled, 0),
        EstateStatus::Unclaimed as u64
    );
    assert_eq!(
        waiting.get(Field::EstateSettled, 1),
        EstateStatus::Transferred as u64
    );
    for simulation in [&mut original, &mut replay] {
        simulation.world.begin(30)?;
        commit_enterprises(simulation)?;
        observed(simulation)?;
    }
    let settled = original.download()?;
    assert_eq!(settled, replay.download()?);
    let successor = settled.actors.at(2).identity;
    let total_cash = (0..3).map(|row| initial.get(Field::Cash, row)).sum::<u64>();
    assert_eq!(settled.get(Field::Cash, 2), total_cash);
    assert_eq!(
        settled.get(Field::Bread, 2),
        (0..3)
            .map(|row| initial.get(Field::Bread, row))
            .sum::<u64>()
    );
    assert_eq!(
        settled.get(Field::EstateSettled, 0),
        EstateStatus::Transferred as u64
    );
    assert_eq!(settled.get(Field::Transit, 0), 0);
    assert_eq!(settled.values.at(shipment), 0);
    assert_eq!(settled.values.at(shipment + 2), 1);
    assert_eq!(settled.values.at(transit + 2), 1);
    let mut dividends = 0;
    for firm in initial
        .actors
        .firm_indices()
        .filter(|&row| initial.actors.at(row).owner == Row(0))
    {
        let actor = settled.actors.at(firm);
        assert_eq!(actor.owner, Row(2));
        let issued = settled
            .ownership
            .iter()
            .find(|ownership| ownership.firm == actor.identity)
            .context("inherited firm")?;
        assert_eq!(issued.shares, sole_share(successor));
        dividends += settled
            .get(Field::BusinessClosingCash, firm)
            .saturating_sub(settled.get(Field::BusinessOpeningCash, firm))
            .min(
                settled
                    .get(Field::Cash, firm)
                    .saturating_sub(settled.get(Field::OperatingReserve, firm)),
            );
    }
    assert!(dividends > 0);
    original.run_stage("declare_dividends")?;
    original.run_stage("distribute_dividends")?;
    assert_eq!(
        original.download()?.get(Field::Cash, 2),
        total_cash + dividends
    );
    assert_eq!(original.observe()?.cash, initial.initial_cash);
    Ok(())
}

#[test]
fn gpu_estate_settlement_preserves_the_owner_of_the_heirs_migration_destination() -> Result<()> {
    let scenario = Scenario::baseline(4, 42, Experiment::Concentrated)?;
    let mut initial = estate_fixture(&scenario, 29, &[0])?;
    initial.set(Field::ParentHousehold, 1, initial.actors.at(0).identity.0);
    let destination = scenario.population_rows();
    let mut firm = initial.actors.at(destination);
    firm.owner = Row(3);
    let issued = initial
        .ownership
        .iter_mut()
        .find(|issued| issued.firm == firm.identity)
        .context("migration destination firm")?;
    issued.shares = sole_share(initial.actors.at(3).identity);
    let ownership = issued.clone();
    initial.actors.set(destination, firm);
    let independent = destination + 1;
    let before = initial.get(Field::Cash, 2);
    let received = initial.get(Field::Cash, independent);
    let fare = u64::from(MOVING_FARE) * initial.get(Field::LivingMembers, 2);
    let mut gpu = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
    let mut requests = vec![RequestWord::NONE; gpu.actors().len()];
    requests[0] = RequestWord::bare(RequestKind::Estate);
    requests[1] = RequestWord::targeting(RequestKind::Move, destination);
    requests[2] = RequestWord::targeting(RequestKind::Move, independent);
    Filed::requests(&gpu, &requests)?.commit(&mut gpu)?;
    observed(&mut gpu)?;
    let settled = gpu.download()?;
    assert_eq!(settled.get(Field::Cash, 2) + fare, before);
    assert_eq!(settled.get(Field::Cash, independent), received + fare);
    assert_eq!(settled.actors.at(destination).owner, Row(3));
    assert!(settled.ownership.contains(&ownership));
    assert!(settled.get(Field::MoveDue, 1) > settled.day);
    Checkpoint::new(&scenario, &settled)?;
    Ok(())
}

#[test]
fn gpu_moves_without_a_valid_destination_count_no_arrival_and_stay_put() -> Result<()> {
    let scenario = Scenario::baseline(4, 42, Experiment::Concentrated)?;
    let mut gpu = Simulation::from_state(scenario.clone(), scenario.initial()?, device(64)?)?;
    let actors = gpu.actors().len();
    for request in [
        RequestWord::targeting(RequestKind::Move, actors),
        RequestWord::bare(RequestKind::Move),
    ] {
        let before = gpu.download()?;
        let mut requests = vec![RequestWord::NONE; actors];
        requests[1] = request;
        registry::apply(&gpu.world, Filed::requests(&gpu, &requests)?.petitions);
        assert_eq!(gpu.download()?, before, "{request:?}");
        assert_eq!(
            FaultFlags::read(&gpu.world.device.read(&gpu.world.faults)?)?,
            FaultFlags::empty()
        );
    }
    Ok(())
}

#[test]
fn gpu_food_migration_pays_living_suppliers_and_skips_estates() -> Result<()> {
    use bad_econ_domain::enterprise::{FoodAccess, HouseholdProduction};
    let mut config = Scenario::baseline(4, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.household_production = HouseholdProduction::industrial();
    let scenario = Scenario::new(config)?;
    for deceased in [&[][..], &[0][..]] {
        let mut initial = estate_fixture(&scenario, 29, deceased)?;
        let bread = (0..initial.actors.len())
            .map(|row| initial.get(Field::Bread, row))
            .sum();
        for row in 0..initial.actors.len() {
            initial.set(Field::Bread, row, 0);
        }
        initial.set(Field::Bread, 0, bread);
        initial.set(Field::ParentHousehold, 2, initial.actors.at(0).identity.0);
        initial.set(Field::LandPlots, 1, 0);
        initial.set(Field::Shortage, 1, 1);
        initial.set(Field::FoodAccess, 1, FoodAccess::MissingSupply as u64);
        let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
        commit_enterprises(&mut gpu)?;
        observed(&mut gpu)?;
        let settled = gpu.download()?;
        match deceased {
            [] => {
                assert_eq!(
                    settled.get(Field::Cash, 0),
                    initial.get(Field::Cash, 0) + 100
                );
                assert_eq!(
                    settled.get(Field::Cash, 1),
                    initial.get(Field::Cash, 1) - 100
                );
                assert!(settled.get(Field::MoveDue, 1) > settled.day);
            }
            _ => {
                assert_eq!(settled.get(Field::Cash, 0), 0);
                assert_eq!(settled.get(Field::Cash, 1), initial.get(Field::Cash, 1));
                assert_eq!(settled.get(Field::MoveDue, 1), 0);
            }
        }
        assert_eq!(gpu.snapshot.cash, initial.initial_cash);
    }
    Ok(())
}

#[test]
fn gpu_estates_retain_assets_without_a_surviving_household() -> Result<()> {
    use bad_econ_domain::enterprise::EstateStatus;
    let scenario = Scenario::baseline(3, 42, Experiment::Concentrated)?;
    let initial = estate_fixture(&scenario, 29, &[0, 1, 2])?;
    let mut gpu = Simulation::from_state(scenario, initial.clone(), device(64)?)?;
    commit_enterprises(&mut gpu)?;
    observed(&mut gpu)?;
    let settled = gpu.download()?;
    assert_eq!(settled.ownership, initial.ownership);
    assert_eq!(settled.actors, initial.actors);
    for row in 0..3 {
        assert_eq!(
            settled.get(Field::EstateSettled, row),
            EstateStatus::Unclaimed as u64
        );
        assert_eq!(settled.get(Field::Cash, row), initial.get(Field::Cash, row));
    }
    assert_eq!(gpu.snapshot.cash, initial.initial_cash);
    Ok(())
}

#[test]
fn gpu_estate_settles_to_a_neighbor_after_creditor_repayment() -> Result<()> {
    use bad_econ_domain::{
        enterprise::EstateStatus,
        finance::{LoanField, LoanStatus},
    };
    let mut config: ScenarioConfig =
        serde_json::from_str(include_str!("../../../../scenarios/institutions.json"))?;
    config.research = None;
    let borrower = &mut config.population.as_mut().context("households")?.households[0];
    borrower.cash = 100;
    let policy = config.finance.as_mut().context("finance policy")?;
    policy.loans[0].borrower = borrower.identity;
    policy.loans[0].daily_rate = 0;
    let scenario = Scenario::new(config)?;
    let initial = estate_fixture(&scenario, 29, &[0])?;
    let cash = initial.get(Field::Cash, 0);
    let layout = scenario
        .config()
        .finance
        .as_ref()
        .context("finance policy")?
        .layout(initial.actors.len() * scenario.fields())?;
    let mut gpu = Simulation::from_state(scenario, initial.clone(), device(64)?)?;
    gpu.run_stage("issue_loans")?;
    commit_enterprises(&mut gpu)?;
    observed(&mut gpu)?;
    let waiting = gpu.download()?;
    assert_eq!(
        waiting.values.at(layout.loan(LoanField::Status, 0)),
        LoanStatus::Active as u64
    );
    assert_eq!(
        waiting.get(Field::EstateSettled, 0),
        EstateStatus::AwaitingSettlement as u64
    );
    assert!(waiting.get(Field::Cash, 0) > cash);
    assert_eq!(waiting.ownership, initial.ownership);
    gpu.world.begin(60)?;
    gpu.run_stage("collect_loans")?;
    commit_enterprises(&mut gpu)?;
    observed(&mut gpu)?;
    let settled = gpu.download()?;
    assert_eq!(
        settled.values.at(layout.loan(LoanField::Status, 0)),
        LoanStatus::Repaid as u64
    );
    assert_eq!(
        settled.get(Field::EstateSettled, 0),
        EstateStatus::Transferred as u64
    );
    assert_eq!(settled.get(Field::Cash, 0), 0);
    assert_eq!(
        settled.get(Field::Cash, 1),
        cash + initial.get(Field::Cash, 1)
    );
    assert_eq!(gpu.snapshot.cash, initial.initial_cash);
    Ok(())
}

#[test]
fn gpu_parent_estates_preserve_inheritance_without_full_state_readback() -> Result<()> {
    let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.research = None;
    config.firms = 6 * Good::COUNT as u32;
    let scenario = Scenario::new(config)?;
    let mut initial = estate_fixture(&scenario, 1700, &[0, 1, 31, 40, 41])?;
    assert!(
        bad_econ_domain::landlords::RentalRegistry::new(&scenario, &initial.actors)
            .landlords()
            .len()
            > 1
    );
    for (child, parent) in [(1, 0), (2, 0), (3, 0), (32, 31), (41, 40)] {
        initial.set(
            Field::ParentHousehold,
            child,
            initial.actors.at(parent).identity.0,
        );
    }
    for (firm, parent) in [(3000, 0), (3001, 31), (3002, 10)] {
        let mut actor = initial.actors.at(firm);
        actor.owner = Row(parent);
        let identity = actor.identity;
        initial.actors.set(firm, actor);
        let household = initial.actors.at(parent).identity;
        let ownership = initial
            .ownership
            .iter_mut()
            .find(|ownership| ownership.firm == identity)
            .context("issued ownership")?;
        ownership.shares = sole_share(household);
    }
    let heir = initial.actors.at(2).identity;
    initial
        .ownership
        .iter_mut()
        .find(|ownership| ownership.firm == initial.actors.at(3000).identity)
        .context("joint ownership")?
        .shares = vec![
        OwnershipShare {
            household: initial.actors.at(0).identity,
            units: 500_000,
        },
        OwnershipShare {
            household: heir,
            units: 500_000,
        },
    ];
    let slot = (initial.day % scenario.ring() as u64) as usize;
    let delivery = initial
        .shipment_coordinate(Good::Bread, slot, scenario.layout(), 0)
        .0 as usize;
    initial.set(Field::Bread, 0, initial.get(Field::Bread, 0) - 1);
    initial
        .values
        .set(delivery, initial.values.at(delivery) + 1);
    initial.values.set(
        (TRANSIT_FIELDS + Good::Bread as usize - 1) * initial.actors.len(),
        initial
            .values
            .at((TRANSIT_FIELDS + Good::Bread as usize - 1) * initial.actors.len())
            + 1,
    );
    initial.set(Field::Transit, 0, initial.get(Field::Transit, 0) + 1);
    let mut requests = vec![RequestWord::NONE; initial.actors.len()];
    for actor in [0, 1, 31, 40, 41] {
        requests[actor] = RequestWord::bare(RequestKind::Estate);
    }
    requests[5] = RequestWord::targeting(RequestKind::Move, 3002);
    requests[3001] = RequestWord::new(RequestKind::Expand, 2);
    initial.set(Field::PendingCapacity, 3001, 2);
    initial.set(Field::InstalledCapital, 3001, 1);
    for formation in [None, Some(6)] {
        let mut initial = initial.clone();
        let mut requests = requests.clone();
        if let Some(parent) = formation {
            let identity = initial.actors.at(parent).identity;
            let person = initial
                .people
                .iter()
                .find(|person| person.household == identity)
                .context("forming household member")?
                .identity;
            initial.set(Field::SplitPerson, parent, person.0);
            requests[parent] = RequestWord::household(HouseholdSplit::Form);
        }
        let mut births = vec![0; requests.len()];
        births[5] = 1;
        let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)
            .context("initial inheritance state")?;
        let pending = Filed::new(&gpu, &requests, &births)?;
        write_births(&gpu, &births);
        let expected = pending.expected(&mut gpu)?;
        let before = gpu.readback_bytes();
        pending.commit(&mut gpu)?;
        assert!(gpu.readback_bytes() - before < initial.values.len() as u64);
        observed(&mut gpu)?;
        let mut reference = Simulation::from_state(scenario.clone(), expected, device(64)?)?;
        assert!(gpu.download()? == reference.download()?);
        assert_eq!(gpu.actors().at(3000).owner, Row(2));
        assert_eq!(gpu.actors().at(3001).owner, Row(32));
        gpu.save()?;
        let case = format!("formation {formation:?}");
        advance_together(&mut gpu, &mut reference, &case)?;
        gpu.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn gpu_household_growth_matches_rebuilds_and_keeps_unrelated_estates_sparse() -> Result<()> {
    let mut config = Scenario::industrial(300, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.household_cash = 1_000_000;
    config.household_liquidity = HouseholdLiquidity::Uniform;
    config.buffer_days = 30;
    config.demography.annual_births_per_million_fertile_women = 0;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    for person in &mut initial.people {
        person.identity = PersonIdentity(person.identity.0 + (1 << 32));
    }
    initial.next_identity = initial
        .next_identity
        .advanced(1 << 32)
        .context("identity capacity exhausted")?;
    for household in 0..scenario.config().households as usize {
        let identity = initial.actors.at(household).identity;
        let selected = initial
            .people
            .iter()
            .position(|person| person.household == identity)
            .context("initial household adult")?;
        initial.set(Field::Worker, household, selected as u64);
    }
    let parents = [0, 31, 299];
    for parent in parents {
        let identity = initial.actors.at(parent).identity;
        let person = initial
            .people
            .iter()
            .filter(|person| person.household == identity)
            .nth(parent % 3)
            .context("household member")?
            .identity;
        initial.set(Field::SplitPerson, parent, person.0);
        initial.set(
            Field::LivingMembers,
            parent,
            initial
                .people
                .iter()
                .filter(|person| person.household == identity)
                .count() as u64,
        );
    }
    let donors = 300..initial.actors.len();
    supply_materials(&mut initial, 1, donors, [(Good::Tools, 2), (Good::Wood, 5)])?;
    initial.set(Field::PendingCapacity, 302, 2);
    initial.set(Field::InstalledCapital, 302, 1);
    let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
    let mut reference = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
    let mut requests = vec![RequestWord::NONE; initial.actors.len()];
    for parent in parents {
        requests[parent] = RequestWord::household(HouseholdSplit::Form);
    }
    requests[1] = RequestWord::produce(Good::Bread);
    requests[5] = RequestWord::targeting(RequestKind::Move, 301);
    requests[300] = RequestWord::bare(RequestKind::Close);
    requests[302] = RequestWord::new(RequestKind::Expand, 2);
    let mut births = vec![0; requests.len()];
    births[0] = 1;
    births[1] = 2;
    births[299] = 2;
    write_births(&gpu, &births);
    write_births(&reference, &births);
    let pending = Filed::new(&gpu, &requests, &births)?;
    pending.commit(&mut gpu)?;
    let expected = pending.expected(&mut reference)?;
    reference
        .replace(scenario.clone(), expected)
        .context("reference household rebuild")?;
    assert_eq!(gpu.download()?, reference.download()?);
    assert_eq!(gpu.snapshot, reference.snapshot);
    gpu.world.save()?;
    let checkpoint = gpu.checkpoint().context("grown household checkpoint")?;
    let restored = Simulation::from_checkpoint(checkpoint, device(64)?)?;
    for simulation in [&gpu, &restored] {
        for actor in [0, 31, 299, 2] {
            let records = [PendingRecord {
                actor,
                request: RequestWord::bare(RequestKind::Estate),
                birth: registry::records::BirthCode::NONE,
            }];
            assert!(registry_plan(simulation, &records)?.is_some());
            assert_eq!(
                simulation
                    .migrations
                    .children(simulation.actors().at(actor as usize).identity)
                    .count(),
                usize::from(actor != 2),
            );
        }
    }
    let before = gpu.download()?;
    let invalid = [bad_econ_economy::registry::HouseholdFormation {
        parent: 0,
        household: gpu.actors().len(),
        person: PersonIdentity(u64::MAX),
    }];
    assert!(
        gpu.populace()
            .form_households(&gpu.world, &invalid, gpu.actors().len() + 1)
            .is_err()
    );
    assert_eq!(gpu.download()?, before);
    for day in 0..3 {
        advance_together(&mut gpu, &mut reference, &format!("day {day}"))?;
    }
    Ok(())
}

#[test]
fn gpu_firm_growth_matches_full_rebuild_with_births_and_migration() -> Result<()> {
    let mut config = Scenario::industrial(300, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.rent = None;
    config.demography.annual_births_per_million_fertile_women = 1_000_000;
    config.buffer_days = 30;
    config.household_cash = 1_000_000;
    let scenario = Scenario::new(config)?;
    let mut initial = Simulation::new(scenario.clone(), device(64)?)?.download()?;
    initial.day = 120;
    let arrival = initial
        .actors
        .at(scenario.config().households as usize + 2)
        .position;
    initial.set(Field::MoveDue, 4, initial.day);
    initial.set(Field::MoveX, 4, arrival.x.into());
    initial.set(Field::MoveY, 4, arrival.y.into());
    for actor in 0..3 {
        let donors = 3..initial.actors.len();
        supply_materials(
            &mut initial,
            actor,
            donors,
            [(Good::Tools, 20), (Good::Wood, 50)],
        )?;
    }
    let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
    let mut reference = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
    for day in 0..2 {
        let source = scenario.config().households as usize + 2;
        let mut requests = vec![RequestWord::NONE; gpu.actors().len()];
        requests[0] = RequestWord::produce(Good::Bread);
        requests[1] = RequestWord::targeting(RequestKind::ProducerEntry, source);
        requests[2] = RequestWord::targeting(RequestKind::DistributorEntry, source);
        let closing = scenario.config().households as usize + day;
        requests[3] = RequestWord::targeting(RequestKind::Move, closing);
        match day {
            0 => requests[4] = RequestWord::bare(RequestKind::Arrive),
            _ => {
                requests[10] = RequestWord::targeting(RequestKind::Invest, closing);
                requests[closing] = RequestWord::bare(RequestKind::Close);
            }
        }
        let mut births = vec![0; requests.len()];
        births[0] = 1;
        births[299] = 2;
        write_births(&gpu, &births);
        write_births(&reference, &births);
        let pending = Filed::new(&gpu, &requests, &births)?;
        if day == 0 {
            let growth = entry_growth(&gpu, &pending.records)?
                .context("growth with an arriving household")?;
            let actors = growth
                .plan
                .actors
                .as_ref()
                .context("prepared arrival rows")?;
            assert_eq!(actors.len(), requests.len());
            assert!(actors.growth_capacity() >= requests.len() + 3);
            pending.rejected_without_memory(&mut gpu)?;
        }
        let previous_state = gpu.world.table(ActorTable::NAME).buffer.clone();
        let previous_audited = gpu.world.read_store::<ActorTable>(Version::Audited)?;
        let previous_stride = gpu.world.table(ActorTable::NAME).stride;
        pending.commit(&mut gpu).context("GPU growth")?;
        if gpu.actors().len() <= previous_stride {
            assert!(tensor::same_buffer(
                &previous_state,
                &gpu.world.table(ActorTable::NAME).buffer
            ));
        }
        assert!(gpu.world.read_store::<ActorTable>(Version::Audited)? == previous_audited);
        assert!(gpu.world.table(ActorTable::NAME).stride > gpu.actors().len());
        let mut expected = pending.expected(&mut reference)?;
        reference
            .world
            .config()
            .towns
            .after_moves(reference.world.clock.day, &mut expected);
        reference.replace(scenario.clone(), expected)?;
        let grown = gpu.download()?;
        assert_eq!(grown, reference.download()?, "growth {day}");
        assert_eq!(gpu.snapshot, reference.snapshot, "growth {day}");
        gpu.world.save()?;
        advance_together(&mut gpu, &mut reference, &format!("day {day}"))?;
    }
    let before = gpu.download()?;
    let mut restored = Simulation::from_checkpoint(gpu.checkpoint()?, device(64)?)?;
    assert_eq!(restored.download()?, before);
    let ledger = gpu.world.table(ActorTable::NAME);
    let mut corrupted = gpu.world.device.read(&ledger.buffer)?;
    let cash = ledger.strip(actor::cash::ID, 0).start;
    corrupted[cash..cash + TICK_WORDS].fill(u32::MAX);
    gpu.world.overwrite::<ActorTable>(&corrupted);
    assert!(gpu.advance().is_err());
    assert_eq!(gpu.download()?, before);
    Ok(())
}

#[test]
fn sparse_settlements_match_rebuilds_with_shared_assets_migration_and_investment() -> Result<()> {
    use bad_econ_domain::enterprise::Ownership;
    let mut config = Scenario::industrial(1000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.research = None;
    config.household_cash = 5000;
    config.household_liquidity = bad_econ_domain::HouseholdLiquidity::Uniform;
    let scenario = Scenario::new(config)?;
    for shareholders in [1, 2] {
        let mut initial = scenario.initial()?;
        initial.day = 31;
        let firm = scenario.config().households as usize;
        let identity = initial.actors.at(firm).identity;
        let ownership = initial
            .ownership
            .iter_mut()
            .find(|owned| owned.firm == identity)
            .unwrap();
        *ownership = Ownership::new(Ownership {
            firm: identity,
            shares: match shareholders {
                1 => sole_share(Identity(1)),
                _ => vec![
                    OwnershipShare {
                        household: Identity(1),
                        units: 333_333,
                    },
                    OwnershipShare {
                        household: Identity(3),
                        units: 666_667,
                    },
                ],
            },
        })?;
        initial.set(Field::MoveDue, 5, 31);
        initial.set(Field::MoveX, 5, 123);
        initial.set(Field::MoveY, 5, 321);
        initial.set(Field::PendingCapacity, firm + 2, 3);
        initial.set(Field::InstalledCapital, firm + 2, 1);
        let shipment = initial
            .shipment_coordinate(
                Good::Grain,
                initial.day as usize % scenario.ring(),
                scenario.layout(),
                firm,
            )
            .0 as usize;
        initial.values.set(shipment, 7);
        initial.set(Field::Grain, firm, initial.get(Field::Grain, firm) - 7);
        initial
            .values
            .set(TRANSIT_FIELDS * initial.actors.len() + firm, 7);
        initial.set(Field::Transit, firm, 7);
        let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
        initial = gpu.download()?;
        let mut requests = vec![RequestWord::NONE; initial.actors.len()];
        requests[4] = RequestWord::targeting(RequestKind::Move, 5);
        requests[5] = RequestWord::bare(RequestKind::Arrive);
        requests[6] = RequestWord::targeting(RequestKind::Invest, firm);
        requests[8] = RequestWord::targeting(RequestKind::Invest, firm + 1);
        requests[firm] = RequestWord::bare(RequestKind::Close);
        requests[firm + 2] = RequestWord::new(RequestKind::Expand, 3);
        let pending = Filed::requests(&gpu, &requests)?;
        pending.rejected_without_memory(&mut gpu)?;
        let readback = gpu.readback_bytes();
        pending.commit(&mut gpu)?;
        assert!(gpu.readback_bytes() - readback < 20 * scenario.fields() as u64 * 8);
        bad_econ_enterprise::transitions(&mut initial, &scenario, &requests)?;
        let mut reference = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
        assert_eq!(gpu.download()?, reference.download()?);
        assert_eq!(gpu.snapshot, reference.snapshot);
        gpu.world.save()?;
        for day in 0..3 {
            advance_together(&mut gpu, &mut reference, &format!("day {day}"))?;
        }
    }
    Ok(())
}

#[test]
fn company_investment_updates_every_site_and_closing_one_site_preserves_the_others() -> Result<()> {
    use bad_econ_domain::{
        company::Company,
        enterprise::{EnterpriseState, Ownership},
    };
    let mut config = Scenario::baseline(8, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = bad_econ_domain::PerMille::ZERO;
    config.companies = vec![Company {
        identity: Identity(9),
        sites: vec![Identity(9), Identity(10)],
    }];
    config.ownership = vec![Ownership {
        firm: Identity(9),
        shares: vec![
            OwnershipShare {
                household: Identity(1),
                units: 500_000,
            },
            OwnershipShare {
                household: Identity(2),
                units: 500_000,
            },
        ],
    }];
    let scenario = Scenario::new(config)?;
    let mut expected = scenario.initial()?;
    let mut gpu = Simulation::from_state(scenario.clone(), expected.clone(), device(64)?)?;
    let mut requests = vec![RequestWord::NONE; expected.actors.len()];
    requests[2] = RequestWord::targeting(RequestKind::Invest, 9);
    requests[9] = RequestWord::bare(RequestKind::Close);
    Filed::requests(&gpu, &requests)?.commit(&mut gpu)?;
    observed(&mut gpu)?;
    bad_econ_enterprise::transitions(&mut expected, &scenario, &requests)?;
    expected.ground.clone_from(&gpu.world.metadata.ground);
    let actual = gpu.download()?;
    assert_eq!(actual, expected);
    let primary = actual
        .ownership
        .iter()
        .find(|entry| entry.firm == Identity(9))
        .unwrap();
    let branch = actual
        .ownership
        .iter()
        .find(|entry| entry.firm == Identity(10))
        .unwrap();
    assert_eq!(primary.shares, branch.shares);
    assert!(
        primary
            .shares
            .iter()
            .any(|share| share.household == Identity(3) && share.units > 0)
    );
    assert_eq!(
        actual.get(Field::EnterpriseStatus, 8),
        EnterpriseState::Operating as u64
    );
    assert_eq!(
        actual.get(Field::EnterpriseStatus, 9),
        EnterpriseState::Closed as u64
    );
    gpu.world.save()?;
    gpu.checkpoint()?.restore()?;
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct MapCells {
    firms: Vec<Vec<u32>>,
}

impl MapCells {
    fn of(simulation: &Simulation) -> Result<Self> {
        Self::over(simulation, simulation.world.table(Profile::NAME))
    }

    fn over(simulation: &Simulation, profiles: &TableStore) -> Result<Self> {
        let map = simulation.world.beside([profiles.clone()]);
        Ok(Self {
            firms: map.grouped::<FirmsByCell>()?,
        })
    }
}

#[test]
fn capacity_changes_preserve_gpu_metadata_spatial_membership_and_rollback() -> Result<()> {
    let scenario = Scenario::industrial(97, 42, Experiment::Baseline)?;
    let actor = 97;
    let initial = scenario.initial()?;
    let mut requests = vec![RequestWord::NONE; initial.actors.len()];
    requests[actor] = RequestWord::new(RequestKind::Expand, 5);
    for capacity in [initial.actors.at(actor).capacity, 0] {
        let mut state = initial.clone();
        let mut firm = state.actors.at(actor);
        firm.capacity = capacity;
        state.actors.set(actor, firm);
        state.set(Field::InstalledCapital, actor, 1);
        state.set(Field::PendingCapacity, actor, 5);
        let mut simulation =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &state)?, device(64)?)?;
        let mut expected = simulation.download()?;
        let cells = MapCells::of(&simulation)?;
        let pending = Filed::requests(&simulation, &requests)?;
        pending.rejected_without_memory(&mut simulation)?;
        pending.commit(&mut simulation)?;
        observed(&mut simulation)?;
        bad_econ_enterprise::transitions(&mut expected, &scenario, &requests)?;
        assert_eq!(simulation.download()?, expected);
        assert_eq!(MapCells::of(&simulation)?, cells);
        assert_eq!(
            simulation
                .world
                .table(Profile::NAME)
                .download(&simulation.world.device)?,
            ProfileSource {
                scenario: &scenario,
                actors: &expected.actors,
            }
            .table(&simulation.world.device)
            .download(&simulation.world.device)?
        );
    }
    Ok(())
}

#[test]
fn firms_joining_and_leaving_a_group_match_rebuilds_on_gpu() -> Result<()> {
    use bad_econ_domain::{enterprise::EnterpriseState, property::ProjectStatus};
    let scenario = Scenario::for_people(
        20_000,
        Detail {
            firms: GroupTarget::at_least_one(66),
            ..Detail::from(GroupTarget::at_least_one(400))
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut initial = scenario.initial()?;
    let firm = scenario.population_rows();
    let [busy, failing, both] = [firm, firm + 1, firm + 2];
    let opening = initial.actors.clone();
    let crew = |row: usize| opening.at(row).capacity / opening.at(row).establishments.open;
    initial.set(Field::PendingCapacity, busy, crew(busy).into());
    initial.set(Field::InstalledCapital, busy, 1);
    let founders = (0..firm)
        .filter(|&row| opening.at(row).capacity == 1)
        .filter(|&row| initial.get(Field::Cash, row) > 1)
        .take(4)
        .collect::<Vec<_>>();
    let &[first, second, third, investor] = founders.as_slice() else {
        anyhow::bail!("not enough founders");
    };
    let mut gpu = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
    let mut expected = gpu.download()?;
    let mut requests = vec![RequestWord::NONE; expected.actors.len()];
    requests[first] = RequestWord::targeting(RequestKind::Join, busy);
    requests[second] = RequestWord::targeting(RequestKind::Join, busy);
    requests[third] = RequestWord::targeting(RequestKind::Join, both);
    requests[investor] = RequestWord::targeting(RequestKind::Join, failing + 2);
    requests[busy] = RequestWord::new(RequestKind::Expand, crew(busy));
    requests[failing] = RequestWord::new(RequestKind::Shrink, crew(failing));
    requests[both] = RequestWord::new(RequestKind::Shrink, crew(both));
    let pending = Filed::requests(&gpu, &requests)?;
    pending.rejected_without_memory(&mut gpu)?;
    pending.commit(&mut gpu)?;
    observed(&mut gpu)?;
    bad_econ_enterprise::transitions(&mut expected, &scenario, &requests)?;
    let actual = gpu.download()?;
    assert_eq!(actual, expected);
    let firms = |row: usize| (opening.at(row), actual.actors.at(row));
    let (before, after) = firms(busy);
    assert_eq!(
        after.establishments,
        before.establishments.joined().joined()
    );
    assert_eq!(after.capacity, before.capacity + crew(busy));
    assert_eq!(
        actual.get(Field::PendingCapacity, busy),
        2 * actual.get(Field::WorkersPerPlot, busy)
    );
    assert_eq!(actual.code::<ProjectStatus>(busy)?, ProjectStatus::Building);
    let (before, after) = firms(failing);
    assert_eq!(after.establishments, before.establishments.halved());
    assert_eq!(after.capacity, before.capacity - crew(failing));
    assert_eq!(
        actual.code::<EnterpriseState>(failing)?,
        EnterpriseState::Dormant
    );
    assert_eq!(
        gpu.world.table(Profile::NAME).download(&gpu.world.device)?,
        ProfileSource {
            scenario: &scenario,
            actors: &expected.actors,
        }
        .table(&gpu.world.device)
        .download(&gpu.world.device)?
    );
    let mut reference = Simulation::from_state(scenario.clone(), expected, device(64)?)?;
    gpu.world.save()?;
    for day in 0..3 {
        advance_together(&mut gpu, &mut reference, &format!("day {day}"))?;
    }
    gpu.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn every_person_in_a_moving_group_pays_a_fare_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        20_000,
        Detail {
            firms: GroupTarget::at_least_one(66),
            ..Detail::from(GroupTarget::at_least_one(400))
        },
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let initial = scenario.initial()?;
    let firm = scenario.population_rows();
    let fare = |row: usize| u64::from(MOVING_FARE) * initial.get(Field::LivingMembers, row);
    let movers = (0..firm)
        .filter(|&row| initial.get(Field::LivingMembers, row) > 1)
        .filter(|&row| initial.get(Field::Cash, row) >= fare(row))
        .take(2)
        .collect::<Vec<_>>();
    let &[apart, beside] = movers.as_slice() else {
        anyhow::bail!("not enough movers");
    };
    let founder = (0..firm)
        .filter(|row| !movers.contains(row))
        .filter(|&row| initial.actors.at(row).capacity == 1)
        .find(|&row| initial.get(Field::Cash, row) > 1)
        .context("founder")?;
    for founding in [
        RequestWord::NONE,
        RequestWord::targeting(RequestKind::Join, firm),
    ] {
        let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
        let mut expected = gpu.download()?;
        let mut requests = vec![RequestWord::NONE; expected.actors.len()];
        requests[apart] = RequestWord::targeting(RequestKind::Move, firm + 5);
        requests[beside] = RequestWord::targeting(RequestKind::Move, firm);
        requests[founder] = founding;
        Filed::requests(&gpu, &requests)?.commit(&mut gpu)?;
        observed(&mut gpu)?;
        bad_econ_enterprise::transitions(&mut expected, &scenario, &requests)?;
        let settled = gpu.download()?;
        assert_eq!(settled, expected, "{founding:?}");
        for mover in [apart, beside] {
            assert_eq!(
                settled.get(Field::Cash, mover) + fare(mover),
                initial.get(Field::Cash, mover),
                "{founding:?}"
            );
        }
        assert_eq!(
            settled.get(Field::Cash, firm + 5),
            initial.get(Field::Cash, firm + 5) + fare(apart),
            "{founding:?}"
        );
    }
    Ok(())
}

#[test]
fn registry_indexes_match_a_rebuild_after_every_day_on_gpu() -> Result<()> {
    let scenario = Scenario::for_people(
        100_000,
        GroupTarget::usual(100_000),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
    let opening = simulation.download()?;
    for day in 1..=4 {
        simulation.advance()?;
        let state = simulation.download()?;
        let world = &simulation.world;
        let device = &world.device;
        assert!(
            simulation.migrations == registry::MigrationRegistry::new(&state),
            "day {day} migrations"
        );
        let rebuilt = Configured::new(device, &scenario, &state);
        assert!(
            world.table(Tenant::NAME).download(device)?
                == rebuilt
                    .config
                    .rental_tables(device)
                    .tenants
                    .download(device)?,
            "day {day} rentals"
        );
        let profiles = ProfileSource {
            scenario: &scenario,
            actors: &state.actors,
        }
        .table(device);
        assert!(
            world.table(Profile::NAME).download(device)? == profiles.download(device)?,
            "day {day} actor profiles"
        );
        assert!(
            MapCells::of(&simulation)? == MapCells::over(&simulation, &profiles)?,
            "day {day} map cells"
        );
        let holdings =
            registry::holdings(device, &state.actors, &state.companies, &state.ownership)?;
        let rebuilt = world.beside(holdings);
        for name in [Owner::NAME, OwnedFirm::NAME, Site::NAME] {
            assert!(
                world.table(name).download(device)? == rebuilt.table(name).download(device)?,
                "day {day} {name}"
            );
        }
        let [current, rebuilt] = [world.table(Share::NAME), rebuilt.table(Share::NAME)];
        let current = ShareMirror::from(current.download(device)?);
        let rebuilt = ShareMirror::from(rebuilt.download(device)?);
        for row in 0..state
            .ownership
            .iter()
            .map(|issued| issued.shares.len())
            .sum::<usize>()
        {
            assert_eq!(current.firm(row), rebuilt.firm(row));
            assert_eq!(current.holder(row), rebuilt.holder(row));
            assert_eq!(current.units(row), rebuilt.units(row));
        }
    }
    let closing = simulation.download()?;
    assert!(opening.actors != closing.actors);
    assert!(opening.ownership != closing.ownership);
    Ok(())
}

struct Ventures {
    scenario: Scenario,
    opening: State,
    requests: Vec<RequestWord>,
    births: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mover {
    Funded,
    Broke,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Founding {
    Entries,
    Nobody,
}

impl Ventures {
    fn new(mover: Mover, founding: Founding) -> Result<Self> {
        let mut config = Scenario::industrial(300, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.buffer_days = 30;
        config.household_cash = 1_000_000;
        let scenario = Scenario::new(config)?;
        let mut day = Simulation::new(scenario.clone(), device(64)?)?;
        day.advance()?;
        let mut opening = day.download()?;
        let firm = scenario.config().households as usize;
        let donors = 1..opening.actors.len();
        supply_materials(
            &mut opening,
            0,
            donors,
            [(Good::Tools, 20), (Good::Wood, 50)],
        )?;
        if let Mover::Broke = mover {
            let short = u64::from(MOVING_FARE) - 1;
            let spare = opening.get(Field::Cash, 3) - short;
            opening.set(Field::Cash, 3, short);
            opening.set(Field::Cash, 20, opening.get(Field::Cash, 20) + spare);
        }
        let mut requests = vec![RequestWord::NONE; opening.actors.len()];
        if let Founding::Entries = founding {
            let parent = (11..firm)
                .find(|&row| opening.get(Field::LivingMembers, row) > 1)
                .context("household that can split")?;
            let identity = opening.actors.at(parent).identity;
            let leaver = opening
                .people
                .iter()
                .find(|person| person.household == identity)
                .context("forming household member")?
                .identity;
            opening.set(Field::SplitPerson, parent, leaver.0);
            requests[0] = RequestWord::produce(Good::Bread);
            requests[parent] = RequestWord::household(HouseholdSplit::Form);
        }
        requests[3] = RequestWord::targeting(RequestKind::Move, firm + 5);
        requests[10] = RequestWord::targeting(RequestKind::Invest, firm);
        requests[firm] = RequestWord::bare(RequestKind::Close);
        let mut births = vec![0; requests.len()];
        births[0] = 1;
        births[299] = 2;
        Ok(Self {
            scenario,
            opening,
            requests,
            births,
        })
    }

    fn open(&self) -> Result<Simulation> {
        let simulation =
            Simulation::from_state(self.scenario.clone(), self.opening.clone(), device(64)?)?;
        write_births(&simulation, &self.births);
        Ok(simulation)
    }

    fn commit(&self, simulation: &mut Simulation) -> Result<()> {
        Filed::new(simulation, &self.requests, &self.births)?.commit(simulation)
    }
}

#[test]
fn a_day_lost_during_or_after_its_registry_commit_is_rewound_whole_on_gpu() -> Result<()> {
    for founding in [Founding::Entries, Founding::Nobody] {
        for mover in [Mover::Broke, Mover::Funded] {
            let case = format!("{founding:?}, {mover:?}");
            let ventures = Ventures::new(mover, founding)?;
            let mut shaken = ventures.open()?;
            let mut steady = ventures.open()?;
            let before = shaken.download()?;
            let checkpoint = shaken.checkpoint()?;
            let rows = shaken.world.rows::<ActorTable>();
            let snapshot = shaken.snapshot.clone();
            let committed = ventures.commit(&mut shaken);
            let grown = match founding {
                Founding::Entries => 2,
                Founding::Nobody => 0,
            };
            assert_eq!(shaken.world.rows::<ActorTable>(), rows + grown, "{case}");
            match mover {
                Mover::Funded => {
                    committed?;
                    let after = shaken.download()?;
                    assert_ne!(after.ownership, before.ownership, "{case}");
                    assert_eq!(after.people.len(), before.people.len() + 2, "{case}");
                    assert!(after.get(Field::MoveDue, 3) > 0, "{case}");
                }
                Mover::Broke => {
                    let error = committed.unwrap_err().to_string();
                    assert!(error.contains("ArithmeticOverflow"), "{case}: {error}");
                }
            }
            shaken.rewind()?;
            shaken.snapshot = snapshot;
            assert!(shaken.download()? == before, "{case}");
            assert!(shaken.checkpoint()? == checkpoint, "{case}");
            assert_eq!(shaken.world.rows::<ActorTable>(), rows, "{case}");
            assert!(shaken.migrations == registry::MigrationRegistry::new(&before));
            write_births(&shaken, &vec![0; rows]);
            write_births(&steady, &vec![0; rows]);
            advance_together(&mut shaken, &mut steady, &case)?;
        }
    }
    Ok(())
}
