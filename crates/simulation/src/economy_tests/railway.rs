use bad_econ_compute::Device;
use bad_econ_core::{
    bundle, system,
    system::RowId,
    table::{Ref, TableName},
    tally::{Fill, Sheet},
    world::TableStore,
};
use bad_econ_economy::configuration::Configured;
use bad_econ_economy::prelude::*;
use bad_econ_freight::transport::railway::freight::Rail;
use bad_econ_freight::transport::railway::routing::FreightRequest;
use bad_econ_freight::transport::railway::*;
use bad_econ_routing::Timetables;
use bad_econ_world::transport::{
    Route,
    rail::{
        Carrier, CarrierMirror, Companies, RailQuoteMirror, RailRouteMirror, Stations, Stop,
        StopMirror,
    },
};

pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::{Context, Result};
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{
        Checkpoint, Experiment, Identity, PerMille, Row, Scenario, ScenarioConfig, State,
        company::Company, railway::RailCapacityField,
    };

    pub(crate) fn railway_config() -> Result<ScenarioConfig> {
        Ok(serde_json::from_str(include_str!(
            "../../../../scenarios/railway.json"
        ))?)
    }

    pub(crate) fn open_lines(state: &mut State, firm: usize, segments: u64) {
        state.set(Field::RailBuilt, firm, segments);
        state.set(Field::RailOperating, firm, segments);
    }

    pub(crate) fn open_every_line(scenario: &Scenario, state: &mut State) {
        let railway = &scenario.config().railway;
        operators(scenario, state)
            .into_iter()
            .zip(&railway.companies)
            .for_each(|(firm, company)| {
                let owned = railway
                    .segments
                    .iter()
                    .filter(|segment| segment.company == company.firm)
                    .count();
                open_lines(state, firm, owned as u64);
            });
    }

    fn opened(scenario: &Scenario, state: &State, workgroup: u32) -> Result<Simulation> {
        Simulation::from_checkpoint(Checkpoint::new(scenario, state)?, device(workgroup)?)
    }

    fn refresh(simulation: &Simulation) {
        [RailStage::Routes, RailStage::Quotes]
            .into_iter()
            .for_each(|stage| run(&simulation.world, stage));
    }

    fn operators(scenario: &Scenario, state: &State) -> Vec<usize> {
        scenario
            .config()
            .railway
            .companies
            .iter()
            .map(|company| {
                state
                    .actors
                    .firm_indices()
                    .find(|&index| state.actors.at(index).identity == company.firm)
                    .expect("railway operator")
            })
            .collect()
    }

    fn unify_operators(config: &mut ScenarioConfig) -> Result<()> {
        let company = Company::new(Company {
            identity: config.railway.companies[0].firm,
            sites: config
                .railway
                .companies
                .iter()
                .map(|company| company.firm)
                .collect(),
        })?;
        for firm in &mut config
            .population
            .as_mut()
            .expect("explicit population")
            .firms
        {
            if company.sites.contains(&firm.identity) {
                firm.owner = Identity(2);
            }
        }
        config.companies.push(company);
        Ok(())
    }

    fn rail_firms(
        config: &mut ScenarioConfig,
    ) -> Result<impl Iterator<Item = &mut bad_econ_domain::FirmSeed>> {
        Ok(config
            .population
            .as_mut()
            .context("railway population")?
            .firms
            .iter_mut()
            .filter(|firm| firm.good == Good::Railway))
    }

    #[test]
    fn rail_upgrades_spend_coal_before_scheduling_service_on_gpu() -> Result<()> {
        let mut config = railway_config()?;
        config.expansion.small_business_per_mille = PerMille::WHOLE;
        config.expansion.industrial_per_mille = PerMille::WHOLE;
        let coal = u64::from(config.railway.construction.coal);
        let capacity = u64::from(config.railway.units_per_level);
        for (index, firm) in rail_firms(&mut config)?.enumerate() {
            firm.capacity = 2;
            firm.inventories[Good::Coal] = coal + index as u64;
            firm.inventories[Good::Steel] = 100;
            firm.inventories[Good::Locomotives] = 10;
        }
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        open_every_line(&scenario, &mut state);
        let firms = operators(&scenario, &state);
        for &row in &firms {
            state.set(Field::Plan, row, 2);
            state.set(Field::Slots, row, 0);
        }
        let geography = scenario.rail_geography();
        for region in 0..geography.regions.len() {
            let at = geography.coordinate(&scenario, &state, RailCapacityField::Demand, region);
            state.values.set(at, 4 * capacity);
        }
        let mut simulation = opened(&scenario, &state, 64)?;
        run(&simulation.world, RailStage::Infrastructure);
        let after = simulation.download()?;
        for (index, &row) in firms.iter().enumerate() {
            assert_eq!(after.get(Field::Coal, row), index as u64);
            assert_eq!(after.get(Field::RailCapacity, row), 2 * capacity);
            assert_eq!(after.get(Field::Railway, row), [0, 111][index]);
        }
        Ok(())
    }

    #[test]
    fn construction_keeps_paid_track_across_a_checkpoint_on_gpu() -> Result<()> {
        let mut config = railway_config()?;
        config.railway.length_unit = 200;
        let materials = config.railway.construction;
        for firm in rail_firms(&mut config)? {
            firm.inventories[Good::Coal] = 500;
            firm.inventories[Good::Steel] = 500;
            firm.inventories[Good::Locomotives] = 100;
        }
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        let firms = operators(&scenario, &state);
        for &row in &firms {
            state.set(Field::Plan, row, 1);
            state.set(Field::Slots, row, 0);
        }
        for day in 1..=3u64 {
            let mut simulation = opened(&scenario, &state, 64)?;
            run(&simulation.world, RailStage::Infrastructure);
            simulation.world.check()?;
            state = simulation.download()?;
            scenario.rail_geography().audit(&scenario, &state)?;
            for (company, &row) in firms.iter().enumerate() {
                let length = 2 + company as u64;
                let units = day.min(length);
                let complete = u64::from(units == length);
                let minutes = state.get(Field::LaborMinutes, row);
                assert_eq!(state.get(Field::BatchWork, row), (units % length) * minutes);
                assert_eq!(state.get(Field::RailBuilt, row), complete);
                assert_eq!(state.get(Field::RailOperating, row), complete);
                assert_eq!(state.get(Field::CrewMinutes, row), 0);
                assert_eq!(
                    state.get(Field::Coal, row),
                    500 - units * u64::from(materials.coal)
                );
                assert_eq!(
                    state.get(Field::Steel, row),
                    500 - units * u64::from(materials.steel)
                );
                assert_eq!(
                    state.get(Field::Locomotives, row),
                    100 - units * u64::from(materials.locomotives)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn regions_share_builders_and_scarce_fuel_on_gpu() -> Result<()> {
        let mut config = railway_config()?;
        config.railway.length_unit = 200;
        config.expansion.small_business_per_mille = PerMille::WHOLE;
        config.expansion.industrial_per_mille = PerMille::WHOLE;
        let capacity = u64::from(config.railway.units_per_level);
        let cost = u64::from(config.railway.construction.coal);
        for firm in rail_firms(&mut config)? {
            firm.capacity = 2;
            firm.inventories[Good::Coal] = cost + 1;
            firm.inventories[Good::Steel] = 500;
            firm.inventories[Good::Locomotives] = 100;
        }
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        open_every_line(&scenario, &mut state);
        let firms = operators(&scenario, &state);
        for (company, &row) in firms.iter().enumerate() {
            state.set(Field::Plan, row, 1 + company as u64);
            state.set(Field::Slots, row, 0);
        }
        let geography = scenario.rail_geography();
        for region in 0..geography.regions.len() {
            let at = geography.coordinate(&scenario, &state, RailCapacityField::Demand, region);
            state.values.set(at, 4 * capacity);
        }
        let mut simulation = opened(&scenario, &state, 64)?;
        run(&simulation.world, RailStage::Infrastructure);
        let after = simulation.download()?;
        geography.audit(&scenario, &after)?;
        for (company, &row) in firms.iter().enumerate() {
            let regions = geography
                .regions
                .iter()
                .enumerate()
                .filter(|(_, record)| record.company == company);
            let count = regions.clone().count() as u64;
            assert!(count > 1);
            assert_eq!(
                after.get(Field::RailCapacity, row),
                (count + company as u64) * capacity
            );
            assert_eq!(after.get(Field::CrewMinutes, row), 0);
            assert_eq!(after.get(Field::Coal, row), [cost + 1, 1][company]);
            let supply = [count * capacity, 111][company];
            assert_eq!(after.get(Field::Railway, row), supply);
            for (region, _) in regions {
                let value = |field| {
                    after
                        .values
                        .at(geography.coordinate(&scenario, &after, field, region))
                };
                let levels = value(RailCapacityField::Level);
                let share = levels * supply / (count + company as u64);
                assert!(value(RailCapacityField::Available).abs_diff(share) <= 1);
            }
        }
        Ok(())
    }

    #[test]
    fn quiet_lines_schedule_a_wagon_and_pay_only_wear_due_today_on_gpu() -> Result<()> {
        let mut config = railway_config()?;
        let wagon = u64::from(bad_econ_domain::Vehicle::Wagon.payload_kilograms());
        config.railway.units_per_level = 20_000;
        for firm in rail_firms(&mut config)? {
            firm.inventories[Good::Coal] = 1000;
            firm.inventories[Good::Steel] = 0;
            firm.inventories[Good::Locomotives] = 0;
        }
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        open_every_line(&scenario, &mut state);
        let firms = operators(&scenario, &state);
        for &row in &firms {
            state.set(Field::Plan, row, 1);
            state.set(Field::Slots, row, 0);
        }
        let geography = scenario.rail_geography();
        let at = geography.coordinate(&scenario, &state, RailCapacityField::Offered, 1);
        state.values.set(at, 8_000);
        let mut simulation = opened(&scenario, &state, 64)?;
        run(&simulation.world, RailStage::Infrastructure);
        let after = simulation.download()?;
        geography.audit(&scenario, &after)?;
        for (company, &row) in firms.iter().enumerate() {
            assert_eq!(after.get(Field::RailCapacity, row), 20_000);
            assert_eq!(
                after.get(Field::Railway, row),
                wagon + 2_000 * company as u64
            );
        }
        let mut idle = after;
        idle.values.set(at, 80_000);
        simulation.world.write_state(&idle.values);
        run(&simulation.world, RailStage::Close);
        let closed = simulation.download()?;
        geography.audit(&scenario, &closed)?;
        for (company, &row) in firms.iter().enumerate() {
            assert_eq!(closed.get(Field::Railway, row), 0);
            assert_eq!(
                closed.get(Field::FinishedToday, row),
                wagon + 2_000 * company as u64
            );
            assert_eq!(closed.get(Field::Produced, row), 0);
            assert_eq!(closed.get(Field::UnscaledProduced, row), 0);
            assert_eq!(closed.get(Field::Coal, row), 1_000);
        }
        run(&simulation.world, RailStage::Infrastructure);
        simulation.world.check()?;
        let rescheduled = simulation.download()?;
        geography.audit(&scenario, &rescheduled)?;
        assert_eq!(rescheduled.get(Field::Railway, firms[1]), wagon + 1_500);
        Ok(())
    }

    #[test]
    fn incident_routes_preserve_original_parallel_segment_ties_on_gpu() -> Result<()> {
        for first in [0usize, 1] {
            let mut config = railway_config()?;
            let mut primary = config.railway.segments[1].clone();
            let mut secondary = primary.clone();
            primary.company = config.railway.companies[first].firm;
            secondary.company = config.railway.companies[1 - first].firm;
            let destination = primary.to;
            config.railway.segments.truncate(1);
            config.railway.segments.extend([primary, secondary]);
            unify_operators(&mut config)?;
            let scenario = Scenario::new(config)?;
            let mut initial = scenario.initial()?;
            open_every_line(&scenario, &mut initial);
            let simulation = opened(&scenario, &initial, 64)?;
            run(&simulation.world, RailStage::Routes);
            let stations = scenario.config().railway.stations();
            let target = stations
                .iter()
                .position(|&position| position == destination)
                .expect("destination station");
            let routes = RailTables::read(&simulation.world.device, network(&simulation))?.routes;
            assert_eq!(routes.distance(target), 900);
            assert_eq!(routes.edge(target), Some(1));
            assert_eq!(routes.foreign(target), 0);
        }
        Ok(())
    }

    #[test]
    fn unchanged_railway_companies_reuse_buffers_and_refresh_remapped_sites_on_gpu() -> Result<()> {
        use bad_econ_domain::Actor;

        let scenario = Scenario::new(railway_config()?)?;
        let device = device(64)?;
        let mut state = scenario.initial()?;
        let built = |state: &State| Network::new(&device, &scenario, state).expect("a railway");
        let original = built(&state);
        let retained = original.updated(&device, &scenario, &state);
        state.actors.extend([Actor {
            identity: state.next_identity.actor(),
            position: state.actors.at(0).position,
            kind: bad_econ_domain::ActorKind::Firm(Good::Bread),
            owner: Row(0),
            capacity: 1,
            establishments: bad_econ_domain::Establishments::ONE,
        }]);
        state.next_identity = state
            .next_identity
            .advanced(1)
            .context("identity capacity exhausted")?;
        let extended = retained.updated(&device, &scenario, &state);
        let shared = |before: &Network, after: &Network| {
            [
                (&before.companies.carriers, &after.companies.carriers),
                (&before.companies.rights, &after.companies.rights),
            ]
            .map(|(before, after)| {
                bad_econ_compute::gpu::tensor::same_buffer(&before.buffer, &after.buffer)
            })
        };
        assert_eq!(shared(&original, &retained), [true; 2]);
        assert_eq!(shared(&original, &extended), [true; 2]);
        let operators = operators(&scenario, &state);
        let first = state.actors.at(operators[0]);
        let second = state.actors.at(operators[1]);
        state.actors.set(operators[0], second);
        state.actors.set(operators[1], first);
        let remapped = extended.updated(&device, &scenario, &state);
        let rebuilt = built(&state);
        assert_eq!(shared(&extended, &remapped), [false; 2]);
        assert_eq!(
            remapped.companies.carriers.download(&device)?,
            rebuilt.companies.carriers.download(&device)?
        );
        assert_eq!(
            remapped.companies.rights.download(&device)?,
            rebuilt.companies.rights.download(&device)?
        );
        Ok(())
    }

    fn network(simulation: &Simulation) -> &Network {
        let config = simulation.world.config();
        config.railway.as_ref().expect("a railway")
    }

    #[derive(Clone, Debug, PartialEq)]
    struct RailTables {
        routes: RailRouteMirror,
        quotes: RailQuoteMirror,
    }

    fn lay(simulation: &mut Simulation, rail: &Network) {
        let world = &mut simulation.world;
        rail.service()
            .into_iter()
            .for_each(|table| world.keep(table.clone()));
        world.adopt(rail.geography().cloned());
    }

    fn priced(simulation: &mut Simulation, rail: &Network) {
        let held = network(simulation).clone();
        lay(simulation, rail);
        refresh(simulation);
        lay(simulation, &held);
    }

    impl RailTables {
        fn read(device: &Device, network: &Network) -> Result<Self> {
            Ok(Self {
                routes: network.routes.download(device)?.into(),
                quotes: network.quotes.download(device)?.into(),
            })
        }

        fn held(simulation: &Simulation) -> Result<Self> {
            Self::read(&simulation.world.device, network(simulation))
        }

        fn write(&self, simulation: &Simulation) {
            let Network { routes, quotes, .. } = network(simulation);
            let device = &simulation.world.device;
            device.write(&routes.buffer, &self.routes.cells.words);
            device.write(&quotes.buffer, &self.quotes.cells.words);
        }

        fn route(&self, row: usize) -> [u32; 5] {
            let routes = &self.routes;
            [
                routes.distance(row),
                routes.foreign(row),
                routes.edge(row).unwrap_or(u32::MAX),
                routes.fee(row),
                routes.visits(row),
            ]
        }

        fn rebuilt(simulation: &mut Simulation, state: &State) -> Result<Self> {
            let config =
                Configured::new(&simulation.world.device, &simulation.world.scenario, state).config;
            let network = config.railway.as_ref().expect("a railway");
            priced(simulation, network);
            Self::read(&simulation.world.device, network)
        }
    }

    fn carriers(simulation: &Simulation) -> Result<CarrierMirror> {
        simulation.world.read::<Carrier>()
    }

    fn carrier_routes(simulation: &Simulation) -> Result<Vec<u32>> {
        let carriers = carriers(simulation)?;
        Ok((0..carriers.cells.rows)
            .map(|row| carriers.routes(row))
            .collect())
    }

    fn route_cache_states(simulation: &Simulation) -> Result<[u32; 2]> {
        let carriers = carriers(simulation)?;
        let stalest = |state: fn(&CarrierMirror, usize) -> u32| {
            (0..carriers.cells.rows)
                .map(|row| state(&carriers, row))
                .min()
                .context("no carriers")
        };
        Ok([
            stalest(CarrierMirror::routes)?,
            stalest(CarrierMirror::quotes)?,
        ])
    }

    #[test]
    fn exact_route_cache_reuses_clean_tables_and_preserves_pending_quotes_on_gpu() -> Result<()> {
        let scenario = Scenario::new(railway_config()?)?;
        let mut state = scenario.initial()?;
        let operators = operators(&scenario, &state);
        for &firm in &operators {
            open_lines(&mut state, firm, 1);
        }
        let mut simulation = opened(&scenario, &state, 64)?;
        let unknown = u32::from(RouteCacheState::Unknown);
        let dirty = u32::from(RouteCacheState::Dirty);
        let clean = u32::from(RouteCacheState::Clean);
        assert_eq!(route_cache_states(&simulation)?, [unknown, unknown]);
        run(&simulation.world, RailStage::Routes);
        assert_eq!(route_cache_states(&simulation)?, [dirty, dirty]);
        run(&simulation.world, RailStage::Quotes);
        assert_eq!(route_cache_states(&simulation)?, [dirty, clean]);
        let original = RailTables::held(&simulation)?;
        let mut marked = original.clone();
        marked.routes.set_distance(0, 0x1234_5678);
        marked.quotes.set_days(0, 0x8765_4321);
        marked.write(&simulation);
        for stage in [RailStage::Routes, RailStage::Routes, RailStage::Quotes] {
            run(&simulation.world, stage);
        }
        assert_eq!(route_cache_states(&simulation)?, [clean, clean]);
        assert_eq!(RailTables::held(&simulation)?, marked);
        original.write(&simulation);
        state.set(Field::RailOperating, operators[1], 0);
        simulation.world.write_state(&state.values);
        run(&simulation.world, RailStage::Quotes);
        assert_eq!(RailTables::held(&simulation)?, original);
        run(&simulation.world, RailStage::Routes);
        assert_eq!(route_cache_states(&simulation)?, [dirty, dirty]);
        run(&simulation.world, RailStage::Routes);
        assert_eq!(route_cache_states(&simulation)?, [clean, dirty]);
        run(&simulation.world, RailStage::Quotes);
        assert_eq!(route_cache_states(&simulation)?, [clean, clean]);
        let suspended = RailTables::held(&simulation)?;
        assert_eq!(suspended, RailTables::rebuilt(&mut simulation, &state)?);
        assert_ne!(suspended, original);
        state.set(Field::RailOperating, operators[1], 1);
        simulation.world.write_state(&state.values);
        refresh(&simulation);
        assert_eq!(RailTables::held(&simulation)?, original);
        assert_eq!(
            RailTables::held(&simulation)?,
            RailTables::rebuilt(&mut simulation, &state)?
        );
        Ok(())
    }

    #[test]
    fn exact_route_cache_initializes_empty_service_and_invalidates_company_access_on_gpu()
    -> Result<()> {
        use bad_econ_domain::railway::RailSharing;

        let mut config = railway_config()?;
        for company in &mut config.railway.companies {
            company.sharing = RailSharing::Private;
        }
        let scenario = Scenario::new(config)?;
        let mut state = scenario.initial()?;
        let mut simulation = opened(&scenario, &state, 64)?;
        refresh(&simulation);
        assert_eq!(
            RailTables::held(&simulation)?,
            RailTables::rebuilt(&mut simulation, &state)?
        );
        for firm in operators(&scenario, &state) {
            open_lines(&mut state, firm, 1);
        }
        simulation.world.write_state(&state.values);
        refresh(&simulation);
        run(&simulation.world, RailStage::Routes);
        let private = RailTables::held(&simulation)?;
        let previous = state.actors.clone();
        let company = Company::new(Company {
            identity: scenario.config().railway.companies[0].firm,
            sites: scenario
                .config()
                .railway
                .companies
                .iter()
                .map(|company| company.firm)
                .collect(),
        })?;
        company.initialize(&mut state)?;
        state.companies.push(company);
        let updated = simulation.world.config().updated(
            &simulation.world.device,
            &scenario,
            &previous,
            &state,
        );
        let before = network(&simulation);
        let after = updated.config.railway.as_ref().expect("a railway");
        let kept = |network: &Network| {
            let tracks = network.tracks.tables().iter();
            tracks
                .chain([&network.routes, &network.quotes])
                .map(|table| table.buffer.clone())
                .collect::<Vec<_>>()
        };
        assert!(
            kept(before)
                .iter()
                .zip(&kept(after))
                .all(
                    |(original, retained)| bad_econ_compute::gpu::tensor::same_buffer(
                        original, retained
                    )
                )
        );
        assert_eq!(RailTables::read(&simulation.world.device, after)?, private);
        simulation.world.reconfigure(updated);
        assert_eq!(
            route_cache_states(&simulation)?,
            [u32::from(RouteCacheState::Unknown); 2]
        );
        let rebuilt = Configured::new(&simulation.world.device, &scenario, &state);
        let rebuilt = rebuilt.config.railway.as_ref().expect("a railway");
        let device = &simulation.world.device;
        let companies = |network: &Network| -> Result<_> {
            let Companies {
                carriers, rights, ..
            } = &network.companies;
            Ok([carriers.download(device)?, rights.download(device)?])
        };
        assert_eq!(companies(network(&simulation))?, companies(rebuilt)?);
        refresh(&simulation);
        let shared = RailTables::held(&simulation)?;
        assert_eq!(shared, RailTables::rebuilt(&mut simulation, &state)?);
        assert_ne!(shared, private);
        Ok(())
    }

    #[test]
    fn carrier_route_cache_preserves_unaffected_rows_and_access_dependencies_on_gpu() -> Result<()>
    {
        use bad_econ_domain::railway::{RailAgreement, RailSharing};

        #[derive(Clone, Copy, Debug)]
        enum Access {
            Private,
            Shared,
            Agreement,
            Unified,
        }

        let clean = u32::from(RouteCacheState::Clean);
        let dirty = u32::from(RouteCacheState::Dirty);
        for workgroup in [32, 256] {
            for access in [
                Access::Private,
                Access::Shared,
                Access::Agreement,
                Access::Unified,
            ] {
                let mut config = railway_config()?;
                for company in &mut config.railway.companies {
                    company.sharing = match access {
                        Access::Shared => RailSharing::Shared,
                        _ => RailSharing::Private,
                    };
                }
                match access {
                    Access::Agreement => config.railway.sharing_agreements.push(RailAgreement {
                        owner: config.railway.companies[1].firm,
                        carrier: config.railway.companies[0].firm,
                    }),
                    Access::Unified => {
                        unify_operators(&mut config)?;
                    }
                    _ => (),
                }
                let scenario = Scenario::new(config)?;
                let mut state = scenario.initial()?;
                let operators = operators(&scenario, &state);
                for &firm in &operators {
                    open_lines(&mut state, firm, 1);
                }
                let mut simulation = opened(&scenario, &state, workgroup)?;
                refresh(&simulation);
                assert_eq!(carrier_routes(&simulation)?, [dirty, dirty]);
                let nodes = network(&simulation).layout.stations as usize;
                let stops = simulation.world.read::<Stop>()?;
                let rows = |stops: &StopMirror, carrier: usize| {
                    (0..stops.cells.rows)
                        .filter(|&stop| stops.carrier(stop) as usize == carrier)
                        .flat_map(|stop| stop * nodes..(stop + 1) * nodes)
                        .collect::<Vec<_>>()
                };
                let rows = [0, 1].map(|carrier| rows(&stops, carrier));
                for owner in [1usize, 0, 1] {
                    let mut marked = RailTables::held(&simulation)?;
                    for (carrier, rows) in rows.iter().enumerate() {
                        marked
                            .routes
                            .set_distance(rows[0], 0x1234_5678 + carrier as u32);
                    }
                    marked.write(&simulation);
                    let firm = operators[owner];
                    state.set(
                        Field::RailOperating,
                        firm,
                        1 - state.get(Field::RailOperating, firm),
                    );
                    simulation.world.write_state(&state.values);
                    let expected = RailTables::rebuilt(&mut simulation, &state)?;
                    run(&simulation.world, RailStage::Routes);
                    let flags = match access {
                        Access::Private => match owner {
                            0 => [dirty, clean],
                            _ => [clean, dirty],
                        },
                        Access::Agreement => match owner {
                            0 => [dirty, clean],
                            _ => [dirty, dirty],
                        },
                        Access::Shared | Access::Unified => [dirty, dirty],
                    };
                    assert_eq!(
                        carrier_routes(&simulation)?,
                        flags,
                        "workgroup {workgroup}, access {access:?}, owner {owner}",
                    );
                    let mut actual = RailTables::held(&simulation)?;
                    for (carrier, rows) in rows.iter().enumerate() {
                        let reference = match flags[carrier] == dirty {
                            true => &expected,
                            false => &marked,
                        };
                        for &row in rows {
                            assert_eq!(
                                actual.route(row),
                                reference.route(row),
                                "carrier {carrier}"
                            );
                        }
                        let first = rows[0];
                        actual
                            .routes
                            .set_distance(first, expected.routes.distance(first));
                    }
                    actual.write(&simulation);
                    run(&simulation.world, RailStage::Quotes);
                    assert_eq!(RailTables::held(&simulation)?, expected);
                    run(&simulation.world, RailStage::Routes);
                    assert_eq!(carrier_routes(&simulation)?, [clean, clean],);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn routes_kept_through_track_changes_match_routes_drawn_afresh_on_gpu() -> Result<()> {
        for scenario in [
            Scenario::new(railway_config()?)?,
            Scenario::industrial(17, 42, Experiment::Baseline)?,
        ] {
            let mut state = scenario.initial()?;
            open_every_line(&scenario, &mut state);
            let operators = operators(&scenario, &state);
            let laid = operators
                .iter()
                .map(|&firm| state.get(Field::RailOperating, firm))
                .collect::<Vec<_>>();
            let mut simulation = opened(&scenario, &state, 64)?;
            refresh(&simulation);
            for round in 0..24u64 {
                let turn = round as usize % operators.len();
                let working = (round * 7 + 3) % (laid[turn] + 1);
                state.set(Field::RailOperating, operators[turn], working);
                simulation.world.write_state(&state.values);
                refresh(&simulation);
                assert_eq!(
                    RailTables::held(&simulation)?,
                    RailTables::rebuilt(&mut simulation, &state)?,
                    "round {round}: company {turn} works {working} of {}",
                    laid[turn],
                );
            }
        }
        Ok(())
    }

    pub struct Trip;

    impl TableName for Trip {
        const NAME: &'static str = "Trip";
    }

    struct Mismatches;

    impl Sheet for Mismatches {}

    #[cube]
    fn same_quote(quoted: &Route, wanted: &Route) -> bool {
        quoted.mode == wanted.mode && quoted.days == wanted.days && quoted.fee == wanted.fee
    }

    #[bundle]
    struct Railway {
        rail: Rail,
        stations: Stations,
    }

    #[cube]
    impl Railway {
        fn agrees(
            &self,
            config: &EconomyConfig,
            profiles: &Profiles<Reading>,
            buyer: u32,
            seller: u32,
            actual: &Route,
        ) -> bool {
            let good = good_word(Good::Grain);
            let timetable = &self.rail.timetable;
            let stops = &self.rail.map.stops;
            let request = FreightRequest::new(profiles, config, timetable, buyer, seller, good);
            let origin = timetable.terminal(seller).station().row();
            let mut expected = request.animal();
            for stop in 0..stops.count() {
                if stops.at(Ref::<Stop>::new(stop)).station().row() == origin {
                    let path = self.rail.candidate(config, &request, stop);
                    if path.preferred_to(&expected) {
                        expected.replace(&path);
                    }
                }
            }
            let quoted = request.quoted(timetable);
            let place = profiles.at(Ref::new(buyer)).location();
            let x = place.x;
            let y = place.y;
            let node = rail_network::nearest_station(&self.stations, x, y);
            let terminal = timetable.terminal(buyer);
            same_quote(actual, &expected.route())
                && (!expected.railed()
                    || quoted.foreign_distance == expected.foreign_distance
                        && quoted.stop == expected.stop)
                && terminal.station().row() == node
                && terminal.distance() == rail_network::station_distance(&self.stations, x, y, node)
        }
    }

    #[system(over = Trip)]
    fn check_quote(
        id: RowId,
        config: EconomyConfig,
        profiles: Profiles<Reading>,
        timetables: Timetables,
        railway: ComptimeOption<Railway>,
        mut mismatches: Fill<Mismatches>,
    ) {
        let buyer = id.row / config.actors;
        let seller = id.row % config.actors;
        let buyer_at = profiles.at(Ref::new(buyer)).location();
        let trip = buyer_at.distance(&profiles.at(Ref::new(seller)).location());
        if trip <= config.search_radius {
            let delivery =
                bad_econ_routing::Delivery::new(buyer, seller, trip, good_word(Good::Grain));
            let actual = bad_econ_routing::route(&config, &timetables, &delivery);
            let mut equal = !actual.networked();
            #[comptime]
            match railway {
                ComptimeOption::Some(railway) => {
                    equal = railway.agrees(&config, &profiles, buyer, seller, &actual);
                }
                ComptimeOption::None => (),
            }
            mismatches.fill(0u32, ticks(u32::cast_from(!equal), 0));
        }
    }

    #[test]
    fn cached_quotes_match_exhaustive_carriers_on_gpu() -> Result<()> {
        let railway = Scenario::new(railway_config()?)?;
        let mut slow = railway.config().clone();
        slow.shipment_speed = 16;
        slow.railway.speed_multiplier = 2;
        let scenarios = [
            railway,
            Scenario::new(slow)?,
            Scenario::industrial(17, 42, Experiment::Baseline)?,
            Scenario::industrial(17, 42, Experiment::Transport)?,
        ];
        for scenario in scenarios {
            let device = device(64)?;
            let simulation = Simulation::new(scenario, device.clone())?;
            for _ in 0..2 {
                for stage in [
                    RailStage::Infrastructure,
                    RailStage::Access,
                    RailStage::Routes,
                    RailStage::Quotes,
                ] {
                    run(&simulation.world, stage);
                }
                simulation.world.check()?;
                let count = simulation.world.metadata.actors.len();
                let trips = TableStore::numbered::<Trip>(&device, count * count);
                let host = simulation.world.beside([trips]);
                let mismatches = host.play().run(check_quote).sheet::<Mismatches>();
                assert_eq!(decode(&device.read(&mismatches)?), [0]);
            }
        }
        Ok(())
    }
}
