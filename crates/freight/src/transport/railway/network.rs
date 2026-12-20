mod topology;

use super::*;
use bad_econ_core::world::TableStore;
use bad_econ_domain::{Identity, Row};
use bad_econ_world::transport::rail::{
    CarrierMirror, Companies, CompanyRecord, RailQuote, RailRoute, TrackRight, TrackRightMirror,
};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use topology::NetworkTopology;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Agreement {
    owner: Identity,
    carrier: Identity,
}

pub fn company_records(
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
) -> Vec<CompanyRecord> {
    let config = &scenario.config().railway;
    let company_identities = state.company_founders();
    let identities = config
        .companies
        .iter()
        .map(|company| {
            company_identities
                .get(&company.firm)
                .copied()
                .unwrap_or(company.firm)
        })
        .collect::<Vec<_>>();
    let fallback = OnceCell::new();
    let site = |identity: Identity| {
        scenario
            .row_of(identity)
            .filter(|&Row(row)| state.actors.identities().get(row) == Some(&identity))
            .map(Row::word)
            .unwrap_or_else(|| {
                fallback.get_or_init(|| {
                    state
                        .actors
                        .firm_indices()
                        .map(|row| (state.actors.at(row).identity, row as u32))
                        .collect::<BTreeMap<_, _>>()
                })[&identity]
            })
    };
    config
        .companies
        .iter()
        .zip(identities)
        .map(|(company, identity)| CompanyRecord {
            firm: site(company.firm),
            founder: site(identity),
            freight_rate: company.freight_rate,
            access_fee: company.access_fee,
            identity,
        })
        .collect()
}

fn carriers(device: &Device, records: &[CompanyRecord]) -> TableStore {
    TableStore::filled::<Carrier, CarrierMirror, _>(device, records, |carriers, row, company| {
        carriers.set_firm(row, company.firm);
        carriers.set_founder(row, company.founder);
        carriers.set_freight_rate(row, company.freight_rate);
        carriers.set_access_fee(row, company.access_fee);
    })
}

fn rights(
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    records: &[CompanyRecord],
) -> TableStore {
    let config = &scenario.config().railway;
    let agreements = config
        .sharing_agreements
        .iter()
        .map(|agreement| Agreement {
            owner: agreement.owner,
            carrier: agreement.carrier,
        })
        .collect::<BTreeSet<_>>();
    let parties = || config.companies.iter().zip(records);
    let granted = parties()
        .flat_map(|(carrier, carrying)| {
            parties()
                .map(|(owner, owning)| {
                    owner.sharing == bad_econ_domain::railway::RailSharing::Shared
                        || owning.identity == carrying.identity
                        || agreements.contains(&Agreement {
                            owner: owner.firm,
                            carrier: carrier.firm,
                        })
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    TableStore::filled::<TrackRight, TrackRightMirror, _>(
        device,
        granted,
        TrackRightMirror::set_granted,
    )
}

pub fn companies(
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    records: Vec<CompanyRecord>,
) -> Companies {
    Companies {
        carriers: self::carriers(device, &records),
        rights: self::rights(device, scenario, &records),
        records,
    }
}

pub fn build(
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
) -> Option<Network> {
    let config = &scenario.config().railway;
    (!config.companies.is_empty()).then(|| {
        let geography = scenario.rail_geography();
        let stations = config.stations();
        let topology = NetworkTopology::new(config, &stations);
        let pairs = stations.len() * stations.len();
        Network {
            availability: RouteAvailability::Available,
            companies: self::companies(device, scenario, self::company_records(scenario, state)),
            routes: TableStore::cleared::<RailRoute>(device, topology.stops() * stations.len()),
            quotes: TableStore::cleared::<RailQuote>(device, pairs * scenario.ring()),
            tracks: topology.tracks(device, config, geography, &stations),
            layout: RailTerms {
                open: 0,
                stations: stations.len() as u32,
                ring: scenario.ring() as u32,
                speed: scenario
                    .config()
                    .shipment_speed
                    .wrapping_mul(config.speed_multiplier),
                length_unit: config.length_unit,
                units_per_level: config.units_per_level,
                fuel: config.fuel,
                first_block: scenario.layout().ring_end() as u32,
                blocks: geography.blocks(scenario.actors()) as u32,
                block_rows: scenario.actors() as u32,
            },
        }
    })
}

pub fn updated(
    network: &Network,
    device: &Device,
    scenario: &bad_econ_domain::Scenario,
    state: &bad_econ_domain::State,
) -> Network {
    let records = self::company_records(scenario, state);
    Network {
        availability: RouteAvailability::Available,
        companies: match records == network.companies.records {
            true => network.companies.clone(),
            false => self::companies(device, scenario, records),
        },
        ..network.clone()
    }
}
