use super::*;
use super::{
    enterprise,
    registry::{
        records::PendingRecord,
        request::{HouseholdSplit, RequestKind, RequestWord},
    },
    storage::{
        flags::{CONTROL_WORDS, FaultFlags},
        layout::*,
    },
    system::{AsBufferArg, System},
};
use crate::simulation::system::LaunchShape;
pub(super) use crate::tests::support::device;
use crate::{domain::*, ledger::Decision};
use anyhow::{Context, Result};

struct WorkerReference {
    actor: usize,
    identity: u64,
}

fn replace_people_preserving_workers(
    state: &mut State,
    people: Vec<crate::domain::demography::Person>,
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

fn compare_market_execution(scenario: Scenario, days: usize) -> Result<()> {
    let initial = scenario.initial()?;
    compare_market_state(scenario, initial, days)
}

fn compare_market_state(scenario: Scenario, initial: State, days: usize) -> Result<()> {
    let mut grouped = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
    let mut reference = Simulation::from_state(scenario, initial, device(64)?)?;
    reference.modes.market_execution = MarketExecution::Reference;
    for day in 0..days {
        for phase in Phase::ALL {
            let expected = reference.phase(phase, Trace::Record)?;
            let actual = grouped.phase(phase, Trace::Record)?;
            assert_eq!(actual.events, expected.events, "day {day} {phase:?}");
            assert_eq!(actual.decisions, expected.decisions, "day {day} {phase:?}");
            assert_eq!(
                grouped.download()?,
                reference.download()?,
                "day {day} {phase:?}"
            );
        }
        assert_eq!(grouped.snapshot, reference.snapshot, "day {day}");
    }
    Ok(())
}

#[test]
fn price_blocks_preserve_rotated_search_and_unaffordable_food_diagnostics() -> Result<()> {
    let mut config = Scenario::baseline(769, 52, Experiment::Baseline)?
        .config()
        .clone();
    config.firms = 3;
    config.population = Some(Population {
        households: (1..=769)
            .map(|identity| HouseholdSeed {
                identity,
                position: match identity % 3 {
                    0 => Position { x: 999, y: 999 },
                    1 => Position { x: 0, y: 0 },
                    _ => Position { x: 500, y: 500 },
                },
                cash: match identity % 4 {
                    0 => 1,
                    1 => 35,
                    _ => 5000,
                },
                inventories: Good::food([0, 0, u64::from(identity > 256) * 100]),
                fatigue: 0,
            })
            .collect(),
        firms: (770..=772)
            .map(|identity| FirmSeed {
                identity,
                position: Position { x: 0, y: 0 },
                owner: 1,
                good: Good::Bread,
                cash: 0,
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique {
                    labor_minutes: 60,
                    input_ticks: 1,
                    output_ticks: 1,
                },
                wage: 1,
                price: 10,
            })
            .collect(),
    });
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    for household in 0..769 {
        initial.set(Field::Price, household, 10 * (household as u64 / 128 + 1));
    }
    compare_market_state(scenario, initial, 2)
}

#[test]
fn grouped_markets_match_coordinate_scheduler_at_every_phase() -> Result<()> {
    for experiment in [
        Experiment::Baseline,
        Experiment::Shortage,
        Experiment::Transport,
        Experiment::Concentrated,
    ] {
        let mut config = Scenario::baseline(193, 42, experiment)?.config().clone();
        config.firms = 12;
        config.batch_size = 31;
        compare_market_execution(Scenario::new(config)?, 2)?;
    }
    Ok(())
}

#[test]
fn cooperative_consumer_markets_preserve_trades_and_accounting_at_every_phase() -> Result<()> {
    for experiment in [Experiment::Baseline, Experiment::Concentrated] {
        let mut config = Scenario::industrial(97, 42, experiment)?.config().clone();
        config.household_cash = 50_000;
        config.household_liquidity = crate::domain::HouseholdLiquidity::Uniform;
        config.buffer_days = 30;
        config.producer_buffer_days = None;
        config.shipment_speed = 1000;
        compare_market_execution(Scenario::new(config)?, 3)?;
    }
    Ok(())
}

struct MarketFault {
    phase: Phase,
    field: Field,
    actor: usize,
}

#[test]
fn grouped_market_faults_match_reference_and_restore_the_audited_state() -> Result<()> {
    let cases = [
        MarketFault {
            phase: Phase::Commitment,
            field: Field::Due,
            actor: 0,
        },
        MarketFault {
            phase: Phase::Commitment,
            field: Field::Escrow,
            actor: 3,
        },
        MarketFault {
            phase: Phase::Commitment,
            field: Field::Pipeline,
            actor: 3,
        },
        MarketFault {
            phase: Phase::Commitment,
            field: Field::Used,
            actor: 4,
        },
        MarketFault {
            phase: Phase::ProvisionPurchase,
            field: Field::Sales,
            actor: 5,
        },
        MarketFault {
            phase: Phase::ProvisionPurchase,
            field: Field::Purchased,
            actor: 0,
        },
    ];
    for case in cases {
        let scenario = Scenario::baseline(3, 42, Experiment::Concentrated)?;
        let initial = scenario.initial()?;
        let mut messages = Vec::new();
        for (execution, trace) in [
            (MarketExecution::Grouped, Trace::Record),
            (MarketExecution::Grouped, Trace::Discard),
            (MarketExecution::Original, Trace::Discard),
            (MarketExecution::Reference, Trace::Record),
        ] {
            let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
            simulation.modes.market_execution = execution;
            for phase in Phase::ALL
                .into_iter()
                .take_while(|phase| *phase != case.phase)
            {
                simulation.phase(phase, Trace::Record)?;
            }
            let mut state = simulation.download()?;
            match case.phase {
                Phase::Commitment => {
                    for firm in 3..6 {
                        state.set(Field::Slots, firm, 1);
                    }
                    if case.actor == 4 {
                        state.set(Field::Slots, 3, 0);
                    }
                }
                _ => {
                    for household in 0..3 {
                        state.set(Field::Bread, household, 0);
                    }
                }
            }
            state.set(case.field, case.actor, u64::MAX);
            simulation.device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            messages.push(simulation.phase(case.phase, trace).unwrap_err().to_string());
            assert_eq!(simulation.download()?, initial);
        }
        assert!(messages.iter().all(|message| message == &messages[0]));
    }
    Ok(())
}

fn estate_fixture(scenario: &Scenario, day: u64, deceased: &[usize]) -> Result<State> {
    use crate::domain::demography::{DeathCause, LivingState};
    let mut state = scenario.initial()?;
    state.day = day;
    let mut living = vec![0; scenario.population_rows()];
    for person in &mut state.people {
        let row = scenario
            .index_of(person.household)
            .context("estate fixture household")?;
        match deceased.contains(&row) {
            true => {
                person.state = LivingState::Deceased {
                    day,
                    cause: DeathCause::Background,
                }
            }
            false => living[row] += u64::from(matches!(person.state, LivingState::Living)),
        }
    }
    for (row, count) in living.into_iter().enumerate() {
        state.set(Field::LivingMembers, row, count);
    }
    Ok(state)
}

#[test]
fn gpu_unclaimed_estates_resume_local_succession_and_dividends_after_restore() -> Result<()> {
    use crate::domain::enterprise::EstateStatus;
    let mut config: ScenarioConfig =
        serde_json::from_str(include_str!("../../scenarios/property.json"))?;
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
    initial.set(Field::ParentHousehold, 1, initial.actors.at(0).identity);
    let accounts = initial.actors.len();
    let shipment = initial
        .shipment_coordinate(Good::Bread, 0, scenario.ring(), 0)
        .0 as usize;
    let transit = (TRANSIT_FIELDS + Good::Bread as usize - 1) * accounts;
    initial.set(Field::Bread, 0, initial.get(Field::Bread, 0) - 1);
    initial.values[shipment] = 1;
    initial.values[transit] = 1;
    initial.set(Field::Transit, 0, 1);
    let mut original = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)
        .context("loading unclaimed estates")?;
    let mut replay = Simulation::from_checkpoint(original.checkpoint()?, device(64)?)
        .context("restoring unclaimed estates")?;
    original.commit_enterprises(RegistryAudit::Full)?;
    replay.commit_enterprises(RegistryAudit::Full)?;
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
        simulation.clock.day = 30;
        simulation.commit_enterprises(RegistryAudit::Full)?;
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
    assert_eq!(settled.values[shipment], 0);
    assert_eq!(settled.values[shipment + 2], 1);
    assert_eq!(settled.values[transit + 2], 1);
    let mut dividends = 0;
    for firm in initial
        .actors
        .firm_indices()
        .filter(|&row| initial.actors.at(row).owner == 0)
    {
        let actor = settled.actors.at(firm);
        assert_eq!(actor.owner, 2);
        let issued = settled
            .ownership
            .iter()
            .find(|ownership| ownership.firm == actor.identity)
            .context("inherited firm")?;
        assert_eq!(
            issued.shares,
            [crate::domain::enterprise::OwnershipShare {
                household: successor,
                units: 1_000_000
            }]
        );
        dividends += settled
            .get(Field::Cash, firm)
            .saturating_sub(settled.get(Field::OperatingReserve, firm));
    }
    assert!(dividends > 0);
    original
        .runtimes
        .ownership
        .as_ref()
        .context("ownership runtime")?
        .distribute(original.gpu(), &original.economy.control);
    assert_eq!(
        original.download()?.get(Field::Cash, 2),
        total_cash + dividends
    );
    assert_eq!(original.observe()?.cash, initial.initial_cash);
    Ok(())
}

#[test]
fn gpu_estate_settlement_preserves_the_owner_of_the_heirs_migration_destination() -> Result<()> {
    use crate::domain::enterprise::OwnershipShare;
    let scenario = Scenario::baseline(4, 42, Experiment::Concentrated)?;
    let mut initial = estate_fixture(&scenario, 29, &[0])?;
    initial.set(Field::ParentHousehold, 1, initial.actors.at(0).identity);
    let destination = scenario.population_rows();
    let mut firm = initial.actors.at(destination);
    firm.owner = 3;
    let issued = initial
        .ownership
        .iter_mut()
        .find(|issued| issued.firm == firm.identity)
        .context("migration destination firm")?;
    issued.shares = vec![OwnershipShare {
        household: initial.actors.at(3).identity,
        units: 1_000_000,
    }];
    let ownership = issued.clone();
    initial.actors.set(destination, firm);
    let mut gpu = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
    let mut requests = vec![RequestWord::NONE; gpu.actors().len()];
    requests[0] = RequestWord::bare(RequestKind::Estate);
    requests[1] = RequestWord::targeting(RequestKind::Move, destination);
    gpu.device.write(
        &gpu.runtimes.enterprise_requests,
        bytemuck::cast_slice(&requests),
    );
    let pending =
        registry::records::PendingRecords::from_dense(&requests, &vec![0; requests.len()])?;
    let plan = registry::RegistryPlan::new(
        &scenario,
        &gpu.metadata,
        &gpu.runtimes.migrations,
        &pending.records,
    )?
    .context("sparse settlement")?;
    gpu.commit_registry(plan, &pending.records)?;
    let settled = gpu.download()?;
    assert_eq!(settled.actors.at(destination).owner, 3);
    assert!(settled.ownership.contains(&ownership));
    assert!(settled.get(Field::MoveDue, 1) > settled.day);
    Checkpoint::new(&scenario, &settled)?;
    Ok(())
}

#[test]
fn gpu_food_migration_pays_living_suppliers_and_skips_estates() -> Result<()> {
    use crate::domain::enterprise::{FoodAccess, HouseholdProduction};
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
        initial.set(Field::ParentHousehold, 2, initial.actors.at(0).identity);
        initial.set(Field::LandPlots, 1, 0);
        initial.set(Field::Shortage, 1, 1);
        initial.set(Field::FoodAccess, 1, FoodAccess::MissingSupply as u64);
        let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
        gpu.commit_enterprises(RegistryAudit::Full)?;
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
    use crate::domain::enterprise::EstateStatus;
    let scenario = Scenario::baseline(3, 42, Experiment::Concentrated)?;
    let initial = estate_fixture(&scenario, 29, &[0, 1, 2])?;
    let mut gpu = Simulation::from_state(scenario, initial.clone(), device(64)?)?;
    gpu.commit_enterprises(RegistryAudit::Full)?;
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
    use crate::domain::{
        enterprise::EstateStatus,
        finance::{LoanField, LoanStatus},
    };
    use crate::simulation::finance::FinanceStage;
    let mut config: ScenarioConfig =
        serde_json::from_str(include_str!("../../scenarios/institutions.json"))?;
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
    gpu.runtimes
        .finance
        .as_ref()
        .context("finance runtime")?
        .phase(&gpu.device, &gpu.economy.state, 29, FinanceStage::Lending)?;
    gpu.commit_enterprises(RegistryAudit::Full)?;
    let waiting = gpu.download()?;
    assert_eq!(
        waiting.values[layout.loan(LoanField::Status, 0)],
        LoanStatus::Active as u64
    );
    assert_eq!(
        waiting.get(Field::EstateSettled, 0),
        EstateStatus::AwaitingSettlement as u64
    );
    assert!(waiting.get(Field::Cash, 0) > cash);
    assert_eq!(waiting.ownership, initial.ownership);
    gpu.clock.day = 60;
    gpu.runtimes
        .finance
        .as_ref()
        .context("finance runtime")?
        .phase(&gpu.device, &gpu.economy.state, 60, FinanceStage::Opening)?;
    gpu.commit_enterprises(RegistryAudit::Full)?;
    let settled = gpu.download()?;
    assert_eq!(
        settled.values[layout.loan(LoanField::Status, 0)],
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
    use crate::domain::enterprise::OwnershipShare;

    let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.research = None;
    config.firms = 6 * Good::COUNT as u32;
    let scenario = Scenario::new(config)?;
    let mut initial = estate_fixture(&scenario, 1700, &[0, 1, 31, 40, 41])?;
    assert!(
        crate::domain::landlords::RentalRegistry::new(&scenario, &initial)
            .accounts
            .len()
            > 1
    );
    for (child, parent) in [(1, 0), (2, 0), (3, 0), (32, 31), (41, 40)] {
        initial.set(
            Field::ParentHousehold,
            child,
            initial.actors.at(parent).identity,
        );
    }
    for (firm, parent) in [(3000, 0), (3001, 31), (3002, 10)] {
        let mut actor = initial.actors.at(firm);
        actor.owner = parent as u32;
        let identity = actor.identity;
        initial.actors.set(firm, actor);
        let household = initial.actors.at(parent).identity;
        let ownership = initial
            .ownership
            .iter_mut()
            .find(|ownership| ownership.firm == identity)
            .context("issued ownership")?;
        ownership.shares = vec![OwnershipShare {
            household,
            units: 1_000_000,
        }];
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
        .shipment_coordinate(Good::Bread, slot, scenario.ring(), 0)
        .0 as usize;
    initial.set(Field::Bread, 0, initial.get(Field::Bread, 0) - 1);
    initial.values[delivery] += 1;
    initial.values[(TRANSIT_FIELDS + Good::Bread as usize - 1) * initial.actors.len()] += 1;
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
            initial.set(Field::SplitPerson, parent, person);
            requests[parent] = RequestWord::household(HouseholdSplit::Form);
        }
        let mut births = vec![0; requests.len()];
        births[5] = 1;
        let pending = registry::records::PendingRecords::from_dense(&requests, &births)?;
        let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)
            .context("initial inheritance state")?;
        gpu.device.write(
            &gpu.runtimes.enterprise_requests,
            bytemuck::cast_slice(&requests),
        );
        gpu.device
            .write(gpu.runtimes.demography.birth_buffer(), &births);
        let mut expected = gpu.download()?;
        let people = gpu
            .runtimes
            .demography
            .reference_births(&gpu.device, &births, expected.next_identity)?
            .download(&gpu.device, &expected, CopyDirection::Save)?;
        replace_people_preserving_workers(&mut expected, people);
        expected.next_identity += 1;
        enterprise::transitions(&mut expected, &scenario, &requests)?;
        let before = gpu.readback_bytes();
        match registry::entries::EntryGrowth::new(
            &scenario,
            &gpu.metadata,
            &gpu.runtimes.migrations,
            &pending.records,
        )? {
            Some(growth) => gpu.commit_entries(
                &growth.requests,
                growth.plan,
                &pending.records,
                RegistryAudit::Full,
            )?,
            None => {
                let plan = registry::RegistryPlan::new(
                    &scenario,
                    &gpu.metadata,
                    &gpu.runtimes.migrations,
                    &pending.records,
                )?
                .context("parent estates must use sparse GPU settlement")?;
                gpu.commit_registry(plan, &pending.records)?;
            }
        }
        assert!(gpu.readback_bytes() - before < initial.values.len() as u64);
        let mut reference =
            Simulation::from_state(scenario.clone(), expected.clone(), device(64)?)?;
        assert!(gpu.download()? == reference.download()?);
        assert_eq!(gpu.actors().at(3000).owner, 2);
        assert_eq!(gpu.actors().at(3001).owner, 32);
        for phase in Phase::ALL {
            gpu.phase(phase, Trace::Discard)?;
            reference.phase(phase, Trace::Discard)?;
            let actual = gpu.download()?;
            let expected = reference.download()?;
            let differences = actual
                .values
                .iter()
                .zip(&expected.values)
                .enumerate()
                .filter(|(_, (actual, expected))| actual != expected)
                .take(12)
                .collect::<Vec<_>>();
            assert!(
                actual == expected,
                "formation {formation:?}, phase {phase:?}: {differences:?}"
            );
        }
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
        person.identity += 1 << 32;
    }
    initial.next_identity += 1 << 32;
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
        initial.set(Field::SplitPerson, parent, person);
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
    for (good, amount) in [(Good::Tools, 2), (Good::Wood, 5)] {
        let field = Field::inventory(good);
        let donor = (300..initial.actors.len())
            .max_by_key(|&actor| initial.get(field, actor))
            .context("material supplier")?;
        initial.set(field, donor, initial.get(field, donor) - amount);
        initial.set(field, 1, initial.get(field, 1) + amount);
    }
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
    for simulation in [&gpu, &reference] {
        simulation
            .device
            .write(simulation.runtimes.demography.birth_buffer(), &births);
    }
    let pending = registry::records::PendingRecords::from_dense(&requests, &births)?;
    let growth = registry::entries::EntryGrowth::new(
        &scenario,
        &gpu.metadata,
        &gpu.runtimes.migrations,
        &pending.records,
    )?
    .context("household growth should use the GPU")?;
    gpu.commit_entries(
        &growth.requests,
        growth.plan,
        &pending.records,
        RegistryAudit::Full,
    )?;
    let mut expected = reference.download()?;
    let people = reference
        .runtimes
        .demography
        .reference_births(&reference.device, &births, expected.next_identity)?
        .download(&reference.device, &expected, CopyDirection::Save)?;
    replace_people_preserving_workers(&mut expected, people);
    expected.next_identity += 3;
    enterprise::enter(&mut expected, &scenario, &requests)?;
    enterprise::transitions(&mut expected, &scenario, &requests)?;
    reference
        .replace(scenario.clone(), expected)
        .context("reference household rebuild")?;
    assert_eq!(gpu.download()?, reference.download()?);
    assert_eq!(gpu.snapshot, reference.snapshot);
    gpu.copy_audited(CopyDirection::Save)?;
    let checkpoint = gpu.checkpoint().context("grown household checkpoint")?;
    let restored = Simulation::from_checkpoint(checkpoint, device(64)?)?;
    for simulation in [&gpu, &restored] {
        for actor in [0, 31, 299, 2] {
            let records = [PendingRecord {
                actor,
                request: RequestWord::bare(RequestKind::Estate),
                birth: 0,
            }];
            let plan = registry::RegistryPlan::new(
                &scenario,
                &simulation.metadata,
                &simulation.runtimes.migrations,
                &records,
            )?;
            assert!(plan.is_some());
            assert_eq!(
                simulation
                    .runtimes
                    .migrations
                    .children(simulation.actors().at(actor as usize).identity)
                    .count(),
                usize::from(actor != 2),
            );
        }
    }
    let before = gpu.download()?;
    let invalid = [enterprise::HouseholdFormation {
        parent: 0,
        household: gpu.actors().len(),
        person: u64::MAX,
    }];
    assert!(
        gpu.runtimes
            .demography
            .form_households(&gpu.device, &invalid, gpu.actors().len() + 1)
            .is_err()
    );
    assert_eq!(gpu.download()?, before);
    for _ in 0..3 {
        gpu.advance()?;
        reference.advance()?;
        assert_eq!(gpu.download()?, reference.download()?);
        assert_eq!(gpu.snapshot, reference.snapshot);
    }
    Ok(())
}

#[test]
fn gpu_firm_growth_matches_full_rebuild_with_births_and_migration() -> Result<()> {
    use crate::domain::commerce::{FLOW_WORDS, HOUSEHOLD_FLOW_WORDS, PORTFOLIO_WORDS};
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
    let homes = scenario.population_rows();
    let tail = (initial.actors.len() - homes) * PORTFOLIO_WORDS;
    initial
        .commercial_history
        .resize(tail + homes * HOUSEHOLD_FLOW_WORDS, 0);
    initial.commercial_history[tail..tail + FLOW_WORDS].copy_from_slice(&[120, 20, 0, 10, 0]);
    let arrival = initial
        .actors
        .at(scenario.config().households as usize + 2)
        .position;
    initial.set(Field::MoveDue, 4, initial.day);
    initial.set(Field::MoveX, 4, arrival.x.into());
    initial.set(Field::MoveY, 4, arrival.y.into());
    for actor in 0..3 {
        for (good, amount) in [(Good::Tools, 20), (Good::Wood, 50)] {
            let field = Field::inventory(good);
            let donor = (3..initial.actors.len())
                .max_by_key(|&index| initial.get(field, index))
                .expect("material supplier");
            initial.set(
                field,
                donor,
                initial
                    .get(field, donor)
                    .checked_sub(amount)
                    .context(format!(
                        "insufficient {good:?}: {}",
                        initial.get(field, donor)
                    ))?,
            );
            initial.set(field, actor, initial.get(field, actor) + amount);
        }
    }
    let mut gpu = Simulation::from_state(scenario.clone(), initial.clone(), device(64)?)?;
    let mut reference = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
    for day in 0..4 {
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
        for simulation in [&gpu, &reference] {
            simulation
                .device
                .write(simulation.runtimes.demography.birth_buffer(), &births);
        }
        let pending = registry::records::PendingRecords::from_dense(&requests, &births)?;
        let entries =
            registry::entries::EntryRequests::new(&scenario, requests.len(), &pending.records)
                .expect("entry requests");
        if day == 0 {
            let growth = registry::entries::EntryGrowth::new(
                &scenario,
                &gpu.metadata,
                &gpu.runtimes.migrations,
                &pending.records,
            )?
            .context("growth with an arriving household")?;
            let actors = growth
                .plan
                .actors
                .as_ref()
                .context("prepared arrival rows")?;
            assert_eq!(actors.len(), requests.len());
            assert!(actors.growth_capacity() >= requests.len() + 3);
            let before = gpu.download()?;
            let budget = gpu.device.memory_budget;
            gpu.device.memory_budget = MemoryBudget::Reported { available_bytes: 2 };
            let plan = registry::RegistryPlan::new(
                &scenario,
                &gpu.metadata,
                &gpu.runtimes.migrations,
                &entries.transitions,
            )?
            .expect("supported transitions");
            assert!(
                gpu.commit_entries(&entries, plan, &pending.records, RegistryAudit::Full)
                    .is_err()
            );
            gpu.device.memory_budget = budget;
            assert_eq!(gpu.download()?, before);
        }
        let plan = registry::RegistryPlan::new(
            &scenario,
            &gpu.metadata,
            &gpu.runtimes.migrations,
            &entries.transitions,
        )?
        .expect("supported transitions");
        let previous_state = gpu.economy.state.clone();
        let previous_audited = gpu.recovery.audited.clone();
        let previous_stride = gpu.economy.config.state_stride;
        gpu.commit_entries(&entries, plan, &pending.records, RegistryAudit::Full)
            .context("GPU growth")?;
        if gpu.actors().len() <= previous_stride as usize {
            assert!(tensor::same_buffer(&previous_state, &gpu.economy.state));
        }
        assert!(gpu.recovery.audited.shares_prefix(&previous_audited));
        assert!(gpu.economy.config.state_stride as usize > gpu.actors().len());
        let mut expected = reference.download()?;
        let people = reference
            .runtimes
            .demography
            .reference_births(&reference.device, &births, expected.next_identity)?
            .download(&reference.device, &expected, CopyDirection::Save)?;
        replace_people_preserving_workers(&mut expected, people);
        expected.next_identity += 2;
        enterprise::enter(&mut expected, &scenario, &requests)?;
        enterprise::transitions(&mut expected, &scenario, &requests)?;
        reference.replace(scenario.clone(), expected)?;
        let grown = gpu.download()?;
        if day == 0 {
            let tail = (grown.actors.len() - homes) * PORTFOLIO_WORDS;
            assert_eq!(
                grown.commercial_history[tail..tail + FLOW_WORDS],
                [120, 20, 0, 10, 0]
            );
        }
        assert_eq!(grown, reference.download()?, "growth {day}");
        assert_eq!(gpu.snapshot, reference.snapshot, "growth {day}");
        gpu.copy_audited(CopyDirection::Save)?;
        gpu.advance()?;
        reference.advance()?;
        assert_eq!(gpu.download()?, reference.download()?, "day {day}");
        assert_eq!(gpu.snapshot, reference.snapshot, "day {day}");
    }
    let before = gpu.download()?;
    let mut restored = Simulation::from_checkpoint(gpu.checkpoint()?, device(64)?)?;
    assert_eq!(restored.download()?, before);
    let mut corrupted = gpu.device.read(&gpu.economy.state)?;
    let cash = Field::Cash as usize * gpu.economy.config.state_stride as usize * TICK_WORDS;
    corrupted[cash..cash + TICK_WORDS].fill(u32::MAX);
    gpu.device.write(&gpu.economy.state, &corrupted);
    assert!(gpu.advance().is_err());
    assert_eq!(gpu.download()?, before);
    Ok(())
}

#[test]
fn sparse_settlements_match_rebuilds_with_shared_assets_migration_and_investment() -> Result<()> {
    use crate::domain::enterprise::{Ownership, OwnershipShare};
    let mut config = Scenario::industrial(1000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.research = None;
    config.household_cash = 5000;
    config.household_liquidity = crate::domain::HouseholdLiquidity::Uniform;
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
                1 => vec![OwnershipShare {
                    household: 1,
                    units: 1_000_000,
                }],
                _ => vec![
                    OwnershipShare {
                        household: 1,
                        units: 333_333,
                    },
                    OwnershipShare {
                        household: 3,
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
                scenario.ring(),
                firm,
            )
            .0 as usize;
        initial.values[shipment] = 7;
        initial.set(Field::Grain, firm, initial.get(Field::Grain, firm) - 7);
        initial.values[TRANSIT_FIELDS * initial.actors.len() + firm] = 7;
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
        let pending =
            registry::records::PendingRecords::from_dense(&requests, &vec![0; requests.len()])?;
        gpu.device.write(
            &gpu.runtimes.enterprise_requests,
            bytemuck::cast_slice(&requests),
        );
        let plan = registry::RegistryPlan::new(
            &scenario,
            &gpu.metadata,
            &gpu.runtimes.migrations,
            &pending.records,
        )?
        .context("sparse settlements")?;
        let budget = gpu.device.memory_budget;
        gpu.device.memory_budget = MemoryBudget::Reported { available_bytes: 2 };
        assert!(gpu.commit_registry(plan, &pending.records).is_err());
        gpu.device.memory_budget = budget;
        assert_eq!(gpu.download()?, initial);
        let plan = registry::RegistryPlan::new(
            &scenario,
            &gpu.metadata,
            &gpu.runtimes.migrations,
            &pending.records,
        )?
        .context("sparse settlements")?;
        let readback = gpu.readback_bytes();
        gpu.commit_registry(plan, &pending.records)?;
        assert!(gpu.readback_bytes() - readback < 20 * scenario.fields() as u64 * 8);
        enterprise::transitions(&mut initial, &scenario, &requests)?;
        let mut reference = Simulation::from_state(scenario.clone(), initial, device(64)?)?;
        assert_eq!(gpu.download()?, reference.download()?);
        assert_eq!(gpu.snapshot, reference.snapshot);
        gpu.copy_audited(CopyDirection::Save)?;
        for _ in 0..3 {
            gpu.advance()?;
            reference.advance()?;
            assert_eq!(gpu.download()?, reference.download()?);
            assert_eq!(gpu.snapshot, reference.snapshot);
        }
    }
    Ok(())
}

#[test]
fn company_investment_updates_every_site_and_closing_one_site_preserves_the_others() -> Result<()> {
    use crate::domain::{
        company::Company,
        enterprise::{EnterpriseState, Ownership, OwnershipShare},
    };
    let mut config = Scenario::baseline(8, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = crate::domain::PerMille::ZERO;
    config.companies = vec![Company {
        identity: 9,
        sites: vec![9, 10],
    }];
    config.ownership = vec![Ownership {
        firm: 9,
        shares: vec![
            OwnershipShare {
                household: 1,
                units: 500_000,
            },
            OwnershipShare {
                household: 2,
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
    let pending =
        registry::records::PendingRecords::from_dense(&requests, &vec![0; requests.len()])?;
    gpu.device.write(
        &gpu.runtimes.enterprise_requests,
        bytemuck::cast_slice(&requests),
    );
    let plan = registry::RegistryPlan::new(
        &scenario,
        &gpu.metadata,
        &gpu.runtimes.migrations,
        &pending.records,
    )?
    .context("company settlement")?;
    gpu.commit_registry(plan, &pending.records)?;
    enterprise::transitions(&mut expected, &scenario, &requests)?;
    let actual = gpu.download()?;
    assert_eq!(actual, expected);
    let primary = actual
        .ownership
        .iter()
        .find(|entry| entry.firm == 9)
        .unwrap();
    let branch = actual
        .ownership
        .iter()
        .find(|entry| entry.firm == 10)
        .unwrap();
    assert_eq!(primary.shares, branch.shares);
    assert!(
        primary
            .shares
            .iter()
            .any(|share| share.household == 3 && share.units > 0)
    );
    assert_eq!(
        actual.get(Field::EnterpriseStatus, 8),
        EnterpriseState::Operating as u64
    );
    assert_eq!(
        actual.get(Field::EnterpriseStatus, 9),
        EnterpriseState::Closed as u64
    );
    gpu.copy_audited(CopyDirection::Save)?;
    gpu.checkpoint()?.restore()?;
    Ok(())
}

fn sparse_market_scenario() -> Result<Scenario> {
    let generated = Scenario::industrial(67, 42, Experiment::Concentrated)?;
    let initial = generated.initial()?;
    let mut config = generated.config().clone();
    if let Some(food) = config.food.as_mut() {
        food.milling = crate::domain::food::MillCalibration::Historical;
    }
    let households = config.households as usize;
    config.population = Some(Population {
        households: (0..households)
            .map(|household| {
                let actor = initial.actors.at(household);
                let mut inventories =
                    Good::ALL.map(|good| initial.get(Field::inventory(good), household));
                inventories[Good::Bread as usize - 1] = match household % 3 {
                    0 => 500,
                    _ => 0,
                };
                HouseholdSeed {
                    identity: actor.identity,
                    position: actor.position,
                    cash: match household % 4 {
                        0 => 1,
                        _ => 5000,
                    },
                    inventories,
                    fatigue: initial.get(Field::Fatigue, household) as u32,
                }
            })
            .collect(),
        firms: (households..initial.actors.len())
            .map(|firm| {
                let actor = initial.actors.at(firm);
                Ok(FirmSeed {
                    identity: actor.identity,
                    position: actor.position,
                    owner: initial.actors.at(actor.owner as usize).identity,
                    good: actor
                        .kind
                        .good()
                        .ok_or_else(|| anyhow::anyhow!("expected a firm"))?,
                    cash: initial.get(Field::Cash, firm),
                    inventories: Good::ALL.map(|good| initial.get(Field::inventory(good), firm)),
                    capacity: actor.capacity,
                    technique: generated.configured_technique(firm),
                    wage: initial.get(Field::Wage, firm) as u32,
                    price: initial.get(Field::Price, firm) as u32,
                })
            })
            .collect::<Result<Vec<_>>>()?,
    });
    Scenario::new(config)
}

#[test]
fn device_markets_and_checkpoint_replay_match_original_gpu_phases() -> Result<()> {
    #[derive(Clone, Copy, Debug)]
    enum Comparison {
        OriginalReplay,
        SparseTrace,
    }

    let device = device(64)?;
    let mut generated = Scenario::industrial(193, 42, Experiment::Baseline)?
        .config()
        .clone();
    generated.demography.annual_births_per_million_fertile_women = 1_000_000;
    for (case, scenario) in [
        (Comparison::OriginalReplay, Scenario::new(generated)?),
        (Comparison::SparseTrace, sparse_market_scenario()?),
    ] {
        let mut actual = Simulation::new(scenario.clone(), device.clone())?;
        let mut expected = Simulation::new(scenario, device.clone())?;
        let traces = match case {
            Comparison::OriginalReplay => {
                expected.modes.market_execution = MarketExecution::Original;
                expected.modes.audit_execution = AuditExecution::Original;
                expected.modes.registry_execution = RegistryExecution::Reference;
                [Trace::Record; 3]
            }
            Comparison::SparseTrace => [Trace::Discard, Trace::Record, Trace::Discard],
        };
        let mut purchases = 0;
        for (day, trace) in traces.into_iter().enumerate() {
            if let (Comparison::OriginalReplay, 1) = (case, day) {
                actual = Simulation::from_checkpoint(expected.checkpoint()?, device.clone())?;
            }
            for phase in Phase::ALL {
                let reference = expected.phase(phase, Trace::Record)?;
                let result = actual.phase(phase, trace)?;
                if let Trace::Record = trace {
                    assert_eq!(
                        result.decisions, reference.decisions,
                        "{case:?} {day} {phase:?}"
                    );
                }
                assert_eq!(
                    result.frontier_depth, reference.frontier_depth,
                    "{case:?} {day} {phase:?}"
                );
                assert_eq!(result.events, reference.events, "{case:?} {day} {phase:?}");
                assert_eq!(
                    actual.download()?,
                    expected.download()?,
                    "{case:?} {day} {phase:?}"
                );
                assert_eq!(actual.snapshot, expected.snapshot);
                if phase == Phase::ProvisionPurchase {
                    purchases += reference
                        .decisions
                        .iter()
                        .filter(|decision| **decision == Decision::Accepted)
                        .count();
                }
            }
        }
        assert!(purchases > 0, "{case:?} completed without a purchase");
        assert_eq!(actual.checkpoint()?, expected.checkpoint()?);
    }
    Ok(())
}

#[test]
fn capacity_changes_preserve_gpu_metadata_spatial_membership_and_rollback() -> Result<()> {
    let scenario = Scenario::industrial(97, 42, Experiment::Baseline)?;
    let actor = 97;
    let initial = scenario.initial()?;
    let mut requests = vec![RequestWord::NONE; initial.actors.len()];
    requests[actor] = RequestWord::new(RequestKind::Expand, 5);
    let pending =
        registry::records::PendingRecords::from_dense(&requests, &vec![0; requests.len()])?;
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
        let spatial = simulation.device.read(&simulation.economy.spatial)?;
        simulation.device.write(
            &simulation.runtimes.enterprise_requests,
            bytemuck::cast_slice(&requests),
        );
        let plan = |simulation: &Simulation| {
            registry::RegistryPlan::new(
                &scenario,
                &simulation.metadata,
                &simulation.runtimes.migrations,
                &pending.records,
            )?
            .context("capacity transition")
        };
        let budget = simulation.device.memory_budget;
        simulation.device.memory_budget = MemoryBudget::Reported { available_bytes: 2 };
        assert!(simulation.commit_registry(plan(&simulation)?, &[]).is_err());
        simulation.device.memory_budget = budget;
        assert_eq!(simulation.download()?, expected);
        simulation.commit_registry(plan(&simulation)?, &[])?;
        enterprise::transitions(&mut expected, &scenario, &requests)?;
        assert_eq!(simulation.download()?, expected);
        assert_eq!(
            simulation.device.read(&simulation.economy.spatial)?,
            spatial
        );
        let rows = expected
            .actors
            .iter()
            .map(|actor| ActorLayout::new(&actor, &scenario))
            .collect::<ActorMetadataRows>();
        assert_eq!(
            simulation.device.read(&simulation.economy.actors)?,
            rows.words()
        );
    }
    Ok(())
}

#[test]
fn speculative_candidates_only_commit_faults_inside_the_visited_prefix() -> Result<()> {
    let mut config = Scenario::baseline(1, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.firms = 9;
    config.bargaining = Some(crate::domain::bargaining::BargainingPolicy {
        legal_minimum: 1,
        quantum: 1,
        daily_cash_cost: 1_000_000,
        funded_other: 0,
        participating_adults: 1,
        normal_day_minutes: 1440,
        work_cost_per_minute: 0,
        desired_wage: 1000,
        mandate: crate::domain::PerMille::literal(500),
        withdrawal: crate::domain::PerMille::ZERO,
        alternatives: crate::domain::PerMille::ZERO,
        concentration: crate::domain::PerMille::ZERO,
        replacements: crate::domain::PerMille::ZERO,
    });
    config.household_production = crate::domain::enterprise::HouseholdProduction::industrial();
    config.population = Some(Population {
        households: vec![HouseholdSeed {
            identity: 1,
            position: Position { x: 500, y: 500 },
            cash: 5000,
            inventories: Good::food([0, 0, 100]),
            fatigue: 0,
        }],
        firms: (2..=10)
            .map(|identity| FirmSeed {
                identity,
                position: Position { x: 500, y: 500 },
                owner: 1,
                good: Good::Bread,
                cash: 5000,
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique::new(1, 1, 1).expect("one-minute packet"),
                wage: 1,
                price: 1,
            })
            .collect(),
    });
    let scenario = Scenario::new(config)?;
    for available in [8, 7] {
        let mut outcomes = Vec::new();
        for execution in [MarketExecution::Grouped, MarketExecution::Original] {
            let mut simulation = Simulation::new(scenario.clone(), device(64)?)?;
            simulation.modes.market_execution = execution;
            let mut state = simulation.download()?;
            state.set(Field::Time, 0, u64::from(u32::MAX));
            for firm in 1..=9 {
                state.set(
                    Field::Slots,
                    firm,
                    u64::from(firm <= available || firm == 9),
                );
                state.set(Field::LaborMinutes, firm, 1);
                state.set(Field::InputTicks, firm, 0);
                state.set(Field::EquipmentCondition, firm, 1000);
            }
            state.set(Field::LaborMinutes, 9, u64::from(u32::MAX));
            state.set(Field::EquipmentCondition, 9, u64::from(u32::MAX));
            simulation.device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&state.values)),
            );
            let mut evidence = PhaseEvidence::default();
            let result = simulation.run_market(
                Market::Labor,
                Phase::Commitment,
                Trace::Record,
                &mut evidence,
            );
            outcomes.push(result.as_ref().err().map(ToString::to_string));
            match available {
                8 => {
                    result?;
                    assert_eq!(
                        simulation.device.read(&simulation.market.work.proposals)?
                            [ProposalLayout::ACTOR],
                        1
                    );
                }
                _ => assert!(
                    outcomes
                        .last()
                        .unwrap()
                        .as_ref()
                        .context("visited fault")?
                        .contains("ARITHMETIC_OVERFLOW")
                ),
            }
        }
        assert_eq!(outcomes[0], outcomes[1]);
    }
    Ok(())
}

#[test]
fn vectorized_opening_matches_serial_deliveries_resets_and_faults_on_gpu() -> Result<()> {
    let scenario = Scenario::baseline(97, 42, Experiment::Transport)?;
    let initial = scenario.initial()?;
    let count = initial.actors.len();
    let workgroup = 64;
    let simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
    for day in [
        0,
        1,
        simulation.economy.config.ring - 1,
        simulation.economy.config.ring + 1,
    ] {
        let mut values = initial.values.clone();
        for actor in 0..count {
            let mut transit = 0;
            for good in 0..Good::COUNT {
                let delivery = (1u64 << 32) + (actor * Good::COUNT + good) as u64;
                let slot = BASE_FIELDS + good * scenario.ring() + day as usize % scenario.ring();
                values[slot * count + actor] = delivery;
                values[(TRANSIT_FIELDS + good) * count + actor] = delivery;
                transit += delivery;
            }
            values[Field::Transit as usize * count + actor] = transit;
            values[Field::ResearchMinutes as usize * count + actor] = 123;
        }
        values[Field::Grain as usize * count] = u64::MAX;
        values[(TRANSIT_FIELDS + Good::COUNT - 1) * count + count - 1] = 0;
        let words = encode(&values);
        let actual = simulation.device.tensor(bytemuck::cast_slice(&words));
        let expected = simulation.device.tensor(bytemuck::cast_slice(&words));
        let actual_control = simulation.device.tensor(&[0; CONTROL_WORDS]);
        let expected_control = simulation.device.tensor(&[0; CONTROL_WORDS]);
        economy::phases::reference::OpeningReference::launch(
            &simulation.device,
            LaunchShape::new(
                simulation.device.count(count),
                cubecl::CubeDim::new_1d(workgroup),
            ),
            economy::phases::reference::OpeningReferenceInputLaunch {
                state: expected.buffer_arg(),
                config: simulation.economy.config.launch(),
                control: expected_control.buffer_arg(),
                day,
            },
        );
        economy::phases::opening::launch(
            &simulation.device,
            &actual,
            &simulation.economy.config,
            &actual_control,
            day,
        );
        assert_eq!(
            simulation.device.read(&actual)?,
            simulation.device.read(&expected)?
        );
        let faults = FaultFlags::read(&simulation.device.read(&actual_control)?)?;
        assert_eq!(
            faults,
            FaultFlags::read(&simulation.device.read(&expected_control)?)?
        );
        assert_eq!(
            faults,
            FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::TRANSIT_UNDERFLOW
        );
    }
    Ok(())
}

#[test]
fn partitioned_audits_match_original_tiles_extrema_and_overflow_on_gpu() -> Result<()> {
    #[derive(Clone, Copy)]
    enum Population {
        Households,
        SparseFirms,
        MultipleFirmTiles,
    }
    #[derive(Clone, Copy)]
    enum Amounts {
        Wide,
        Overflow,
    }
    let workgroup = 64;
    for population in [
        Population::Households,
        Population::SparseFirms,
        Population::MultipleFirmTiles,
    ] {
        let mut config = Scenario::baseline(4097, 42, Experiment::Baseline)?
            .config()
            .clone();
        config.firms = match population {
            Population::Households => 3,
            Population::SparseFirms => 7,
            Population::MultipleFirmTiles => 4097,
        };
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
        let mut initial = scenario.initial()?;
        for index in 0..initial.actors.len() {
            let mut actor = initial.actors.at(index);
            if let Population::Households = population {
                actor.kind = crate::domain::ActorKind::Household;
                initial.actors.set(index, actor.clone());
            }
            let wage = match actor.kind {
                crate::domain::ActorKind::Household => u64::MAX,
                crate::domain::ActorKind::Firm(_) => (1u64 << 40) + index as u64,
            };
            initial.set(Field::Wage, index, wage);
            initial.set(Field::Price, index, (1u64 << 41) + index as u64);
            initial.set(
                Field::EnterpriseStatus,
                index,
                match index % 2 {
                    0 => crate::domain::enterprise::EnterpriseState::Operating as u64,
                    _ => crate::domain::enterprise::EnterpriseState::Closed as u64,
                },
            );
            initial.set(Field::EnterpriseModel, index, (index % 2) as u64);
            initial.set(Field::HousingStatus, index, (index % 2) as u64);
            initial.set(Field::LivingMembers, index, (index % 3) as u64);
        }
        simulation.economy.actors = simulation.device.tensor(
            &initial
                .actors
                .iter()
                .map(|actor| ActorLayout::new(&actor, &scenario))
                .collect::<ActorMetadataRows>()
                .words(),
        );
        simulation.economy.spatial = simulation
            .device
            .tensor(&SpatialIndex::new(&scenario, &initial).words);
        simulation.observation.audit =
            economy::accounting::audit::AuditBuffers::new(&simulation.device, &initial.actors);
        simulation.metadata.actors = initial.actors.clone();
        for amounts in [Amounts::Wide, Amounts::Overflow] {
            if let Amounts::Overflow = amounts {
                for index in 0..initial.actors.len() {
                    initial.set(Field::Wage, index, u64::from(u32::MAX));
                    initial.set(
                        Field::EnterpriseStatus,
                        index,
                        crate::domain::enterprise::EnterpriseState::Operating as u64,
                    );
                }
            }
            simulation.device.write(
                &simulation.economy.state,
                bytemuck::cast_slice(&encode(&tensor::state_values(
                    &initial.values,
                    initial.actors.len(),
                    simulation.economy.config.state_stride as usize,
                ))),
            );
            let poison = match amounts {
                Amounts::Wide => u32::MAX,
                Amounts::Overflow => 0,
            };
            simulation.device.write(
                &simulation.market.work.events,
                &vec![poison; simulation.market.work.events.meta.num_elements()],
            );
            simulation.modes.audit_execution = AuditExecution::Tiled;
            let actual = simulation.observe();
            let totals = simulation.device.read_range(
                &simulation.observation.summary,
                0,
                SummaryLayout::WORDS,
            )?;
            let control = simulation.device.read(&simulation.economy.control)?;
            simulation.modes.audit_execution = AuditExecution::Original;
            let expected = simulation.observe();
            assert_eq!(actual.is_ok(), expected.is_ok());
            assert_eq!(
                totals,
                simulation.device.read_range(
                    &simulation.observation.summary,
                    0,
                    SummaryLayout::WORDS
                )?
            );
            assert_eq!(
                control,
                simulation.device.read(&simulation.economy.control)?
            );
            let faults = match (amounts, population) {
                (Amounts::Overflow, Population::SparseFirms | Population::MultipleFirmTiles) => {
                    FaultFlags::ARITHMETIC_OVERFLOW
                }
                _ => FaultFlags::empty(),
            };
            assert_eq!(FaultFlags::read(&control)?, faults);
            if let (Ok(actual), Ok(expected)) = (actual, expected) {
                assert_eq!(actual, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn parallel_transit_audits_match_serial_mismatch_and_overflow_faults_on_gpu() -> Result<()> {
    let scenario = Scenario::baseline(97, 42, Experiment::Transport)?;
    let workgroup = 64;
    let mut simulation = Simulation::new(scenario.clone(), device(workgroup)?)?;
    let mut state = scenario.initial()?;
    let count = state.actors.len();
    state.values[(BASE_FIELDS + scenario.ring() * (Good::COUNT - 1)) * count + count - 1] =
        u64::MAX;
    state.values[(BASE_FIELDS + scenario.ring() * (Good::COUNT - 1) + 1) * count + count - 1] = 1;
    state.values[(TRANSIT_FIELDS + Good::COUNT - 1) * count + count - 1] = 7;
    simulation.device.write(
        &simulation.economy.state,
        bytemuck::cast_slice(&encode(&state.values)),
    );
    assert!(simulation.observe().is_err());
    let actual = FaultFlags::read(&simulation.device.read(&simulation.economy.control)?)?;
    simulation.modes.audit_execution = AuditExecution::Original;
    assert!(simulation.observe().is_err());
    let expected = FaultFlags::read(&simulation.device.read(&simulation.economy.control)?)?;
    assert_eq!(actual, expected);
    assert_eq!(
        actual,
        FaultFlags::ARITHMETIC_OVERFLOW | FaultFlags::TRANSIT_MISMATCH
    );
    Ok(())
}

#[test]
fn property_allocation_fault_restores_the_audited_gpu_state() -> Result<()> {
    let config = serde_json::from_str(include_str!("../../scenarios/property.json"))?;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.set(Field::DisplacedPlots, 1, u64::MAX);
    let mut simulation = Simulation::from_state(scenario, initial, device(64)?)?;
    let before = simulation.download()?;
    let checkpoint = simulation.checkpoint()?;
    let phase_error = simulation
        .phase(Phase::Opening, Trace::Discard)
        .unwrap_err();
    match simulation.status {
        RuntimeState::Fault {
            last_audited_day: 0,
            ..
        } => (),
        ref status => panic!("unexpected phase status {status:?}"),
    }
    assert_eq!(simulation.download()?, before);
    simulation.command(crate::runtime::SimulationCommand::Restore(
        checkpoint.clone().into(),
    ))?;
    let day_error = simulation.advance().unwrap_err();
    assert_eq!(phase_error.to_string(), day_error.to_string());
    assert_eq!(simulation.checkpoint()?, checkpoint);
    assert!(matches!(simulation.status, RuntimeState::Fault { .. }));
    assert_eq!(simulation.download()?, before);
    Ok(())
}

fn acquisition_config(seed: u64) -> Result<ScenarioConfig> {
    let mut config = Scenario::baseline(4, seed, Experiment::Concentrated)?
        .config()
        .clone();
    config.reserve = 0;
    let position = Position { x: 1, y: 1 };
    config.population = Some(Population {
        households: (1..=4)
            .map(|identity| HouseholdSeed {
                identity,
                position,
                cash: 0,
                inventories: Good::food([0, 0, 30]),
                fatigue: 0,
            })
            .collect(),
        firms: (5..=7)
            .map(|identity| FirmSeed {
                identity,
                position,
                owner: match identity {
                    5 => 1,
                    _ => 2,
                },
                good: Good::Bread,
                cash: match identity {
                    5 => 10_000,
                    6 => 40,
                    _ => 41,
                },
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique {
                    labor_minutes: 60,
                    input_ticks: 1,
                    output_ticks: 1,
                },
                wage: 1,
                price: 10,
            })
            .collect(),
    });
    Ok(config)
}

fn monthly_review_state(scenario: &Scenario) -> Result<State> {
    let mut state = scenario.initial()?;
    state.day = 30;
    for household in 0..4 {
        state.set(Field::LivingMembers, household, 1);
    }
    Ok(state)
}

#[test]
fn company_purchases_price_all_sites_and_respect_each_shareholder_on_gpu() -> Result<()> {
    use crate::domain::{
        company::Company,
        enterprise::{Ownership, OwnershipShare},
    };

    let device = device(64)?;
    for (seed, opening, closing, reserve, sold) in [
        (2, 50, 50, 0, true),
        (1, 50, 50, 0, false),
        (2, 50, 100, 0, false),
        (1, 100, 50, 0, true),
        (2, 50, 50, 9900, false),
    ] {
        let mut config = acquisition_config(seed)?;
        config.reserve = reserve;
        config.companies = vec![Company {
            identity: 6,
            sites: vec![6, 7],
        }];
        config.ownership = vec![Ownership {
            firm: 6,
            shares: vec![
                OwnershipShare {
                    household: 2,
                    units: 250_000,
                },
                OwnershipShare {
                    household: 3,
                    units: 750_000,
                },
            ],
        }];
        let scenario = Scenario::new(config)?;
        let mut state = monthly_review_state(&scenario)?;
        state.set(Field::BusinessOpeningCash, 6, opening);
        state.set(Field::BusinessClosingCash, 6, closing);
        state.set(Field::BusinessRevenue, 6, closing);
        state.set(Field::BusinessOpeningCash, 4, 60);
        state.set(Field::BusinessClosingCash, 4, 50);
        let mut sim = Simulation::from_state(scenario.clone(), state.clone(), device.clone())?;
        sim.commit_enterprises(RegistryAudit::Full)?;
        let actual = sim.download()?;
        assert_eq!(
            actual.company_identity(7) == 5,
            sold,
            "seed {seed} with profit {} and reserve {reserve}",
            i128::from(closing) - i128::from(opening)
        );
        let price = match sold {
            true => 281,
            false => 0,
        };
        assert_eq!(actual.get(Field::Cash, 4), 10_000 - price);
        assert_eq!(actual.get(Field::Cash, 1), price / 4);
        assert_eq!(actual.get(Field::Cash, 2), price - price / 4);
        assert_eq!(actual.get(Field::Cash, 5), 40);
        assert_eq!(actual.get(Field::Cash, 6), 41);
        assert_eq!(actual.actors.at(6).owner, u32::from(!sold));
        assert_eq!(actual.ownership[2].shares, actual.ownership[1].shares);
        assert_eq!(
            actual.get(Field::InvestmentFirm, 1),
            if sold { 0 } else { 7 }
        );
        #[cfg(feature = "viewer")]
        {
            let rows = sim.company_report()?.companies;
            assert_eq!(rows.len(), if sold { 1 } else { 2 });
            let owner = rows
                .iter()
                .find(|company| company.identity == actual.company_identity(7))
                .unwrap();
            assert_eq!(owner.size.sites, if sold { 3 } else { 2 });
            assert_eq!(owner.size.worker_capacity, owner.size.sites as u64);
            assert_eq!(
                owner.profit,
                i128::from(closing) - i128::from(opening) - if sold { 10 } else { 0 }
            );
        }
        let mut reference = Simulation::from_state(scenario, state, device.clone())?;
        reference.modes.registry_execution = RegistryExecution::Reference;
        reference.commit_enterprises(RegistryAudit::Full)?;
        assert_eq!(actual, reference.download()?);
        sim.copy_audited(CopyDirection::Save)?;
        let mut replay = Simulation::from_checkpoint(sim.checkpoint()?, device.clone())?;
        assert_eq!(actual, replay.download()?);
    }
    Ok(())
}

#[test]
fn company_purchases_prefer_familiar_lines_and_require_scale_to_diversify_on_gpu() -> Result<()> {
    use crate::domain::{company::Company, enterprise::Distributor};

    #[derive(Clone, Copy, Debug)]
    enum Target {
        OtherProduct,
        OtherModel,
        MixedCompany,
        FamiliarAlternative,
    }

    let device = device(64)?;
    for (target, capacity, site_count, acquired) in [
        (Target::OtherProduct, 249, 2, false),
        (Target::OtherProduct, 250, 2, true),
        (Target::OtherProduct, 24, 24, false),
        (Target::OtherProduct, 25, 25, true),
        (Target::OtherModel, 249, 2, false),
        (Target::OtherModel, 250, 2, true),
        (Target::MixedCompany, 249, 1, false),
        (Target::FamiliarAlternative, 250, 1, true),
    ] {
        let mut config = acquisition_config(2)?;
        let population = config
            .population
            .as_mut()
            .context("acquisition population")?;
        let base = population.firms[0].clone();
        let buyer = &mut population.firms[0];
        buyer.capacity = capacity - (site_count - 1);
        let mut buyer_sites = vec![buyer.identity];
        for number in 1..site_count {
            let id = 7 + u64::from(number);
            buyer_sites.push(id);
            population.firms.push(FirmSeed {
                identity: id,
                cash: 0,
                capacity: 1,
                ..base.clone()
            });
        }
        config.firms = population.firms.len() as u32;
        config.companies = vec![Company {
            identity: 5,
            sites: buyer_sites,
        }];
        match target {
            Target::OtherProduct => {
                population.firms[1].good = Good::Flour;
                population.firms[2].good = Good::Flour;
            }
            Target::OtherModel => {
                config.distributors = [6, 7]
                    .map(|firm| Distributor {
                        firm,
                        good: Good::Bread,
                        handling_minutes: 60,
                        units_per_shift: 2,
                        reserve_days: 1,
                        margin_per_mille: crate::domain::PerMille::literal(100),
                    })
                    .to_vec();
            }
            Target::MixedCompany => {
                population.firms[1].good = Good::Flour;
                config.companies.push(Company {
                    identity: 6,
                    sites: vec![6, 7],
                });
            }
            Target::FamiliarAlternative => {
                population.firms[1].good = Good::Flour;
            }
        }
        let scenario = Scenario::new(config)?;
        let initial = monthly_review_state(&scenario)?;
        let mut simulation = Simulation::from_state(scenario, initial, device.clone())?;
        simulation.commit_enterprises(RegistryAudit::Full)?;
        let state = simulation.download()?;
        let bought = [6, 7]
            .into_iter()
            .filter(|&id| state.company_identity(id) == 5)
            .collect::<Vec<_>>();
        assert_eq!(
            bought.len(),
            usize::from(acquired),
            "{target:?} at {capacity} worker places and {site_count} sites"
        );
        if let Target::FamiliarAlternative = target {
            assert_eq!(bought, vec![7]);
        }
    }
    Ok(())
}
