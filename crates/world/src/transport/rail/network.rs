mod topology;

use super::{
    Carrier, CarrierMirror, RailQuote, RailRoute, RailTerms, Terminal, TrackRight, TrackRightMirror,
};
use crate::transport::NetworkActivity;
use bad_econ_compute::Device;
use bad_econ_core::world::{Store, TableStore};
use bad_econ_domain::{
    Identity, Row, Scenario, State,
    railway::{RailAgreement, RailSharing},
};
use topology::NetworkTopology;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompanyRecord {
    firm: u32,
    founder: u32,
    freight_rate: u32,
    access_fee: u32,
    identity: Identity,
}

impl CompanyRecord {
    fn all(scenario: &Scenario, state: &State) -> Vec<Self> {
        let founders = state.company_founders();
        let site = |identity: Identity| {
            scenario
                .row_of(identity)
                .filter(|&Row(row)| state.actors.identities().get(row) == Some(&identity))
                .or_else(|| state.actors.row_of(identity))
                .expect("railway operator")
                .word()
        };
        scenario
            .config()
            .railway
            .companies
            .iter()
            .map(|company| {
                let identity = founders.get(&company.firm).copied().unwrap_or(company.firm);
                Self {
                    firm: site(company.firm),
                    founder: site(identity),
                    freight_rate: company.freight_rate,
                    access_fee: company.access_fee,
                    identity,
                }
            })
            .collect()
    }
}

#[derive(Clone)]
pub struct Companies {
    pub records: Vec<CompanyRecord>,
    pub carriers: TableStore,
    pub rights: TableStore,
}

impl Companies {
    fn new(device: &Device, scenario: &Scenario, records: Vec<CompanyRecord>) -> Self {
        let config = &scenario.config().railway;
        let parties = || config.companies.iter().zip(&records);
        let granted = parties()
            .flat_map(|(carrier, carrying)| {
                parties().map(move |(owner, owning)| {
                    owner.sharing == RailSharing::Shared
                        || owning.identity == carrying.identity
                        || config.sharing_agreements.contains(&RailAgreement {
                            owner: owner.firm,
                            carrier: carrier.firm,
                        })
                })
            })
            .collect::<Vec<_>>();
        Self {
            carriers: TableStore::filled::<Carrier, CarrierMirror, _>(
                device,
                &records,
                |carriers, row, company| {
                    carriers.set_firm(row, company.firm);
                    carriers.set_founder(row, company.founder);
                    carriers.set_freight_rate(row, company.freight_rate);
                    carriers.set_access_fee(row, company.access_fee);
                },
            ),
            rights: TableStore::filled::<TrackRight, TrackRightMirror, _>(
                device,
                granted,
                TrackRightMirror::set_granted,
            ),
            records,
        }
    }
}

#[derive(Clone)]
pub struct Network {
    pub activity: NetworkActivity,
    pub companies: Companies,
    pub tracks: Store,
    pub routes: TableStore,
    pub quotes: TableStore,
    pub layout: RailTerms,
}

impl Network {
    pub fn new(device: &Device, scenario: &Scenario, state: &State) -> Option<Self> {
        let config = &scenario.config().railway;
        (!config.companies.is_empty()).then(|| {
            let stations = config.stations();
            let topology = NetworkTopology::new(config, &stations);
            let pairs = stations.len() * stations.len();
            Self {
                activity: NetworkActivity::Active,
                companies: Companies::new(device, scenario, CompanyRecord::all(scenario, state)),
                routes: TableStore::cleared::<RailRoute>(device, topology.stops() * stations.len()),
                quotes: TableStore::cleared::<RailQuote>(device, pairs * scenario.ring()),
                tracks: topology.tracks(device, config, scenario.rail_geography(), &stations),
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
                    block_rows: scenario.actors() as u32,
                },
            }
        })
    }

    pub fn updated(&self, device: &Device, scenario: &Scenario, state: &State) -> Self {
        let records = CompanyRecord::all(scenario, state);
        Self {
            activity: NetworkActivity::Active,
            companies: match records == self.companies.records {
                true => self.companies.clone(),
                false => Companies::new(device, scenario, records),
            },
            ..self.clone()
        }
    }

    pub fn terms(&self) -> RailTerms {
        RailTerms {
            open: match self.activity {
                NetworkActivity::Active => 1,
                NetworkActivity::Dormant => 0,
            },
            ..self.layout
        }
    }

    pub fn geography(&self) -> impl Iterator<Item = &TableStore> {
        self.tracks.tables().iter().chain([&self.companies.rights])
    }

    pub fn service(&self) -> [&TableStore; 3] {
        [&self.companies.carriers, &self.routes, &self.quotes]
    }

    pub fn terminals(device: &Device, actors: usize) -> TableStore {
        TableStore::cleared::<Terminal>(device, actors)
    }
}
