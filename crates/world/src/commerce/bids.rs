use super::directory::BrokerDirectory;
use crate::configuration;
use bad_econ_compute::Device;
use bad_econ_compute::parallel::{self, scatter::ScatterGroups};
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_domain::ledger::TickLayout;
use bad_econ_domain::{ActorRows, enterprise::CommercialNetworks};
use burn_wgpu::CubeTensor;

pub const MAILBOX_START: usize =
    configuration::HARVEST_CALENDAR_START + bad_econ_domain::calendar::DAYS_PER_YEAR as usize;

pub const BID_ROWS: u32 = 32;

pub const BID_BORDERS: usize = BID_ROWS as usize + 1;

pub const BID_WORDS: usize = BidRecord::WORDS;

pub const BID_FIELDS: usize = BidTerms::WORDS;

pub const BID_COLUMNS: usize = BID_FIELDS + BID_WORDS;

pub const BID_BORDER_WORDS: usize = 2 * BID_BORDERS;

word_layout!(
    pub struct BidTerms {
        unit_price: u32 => UNIT_PRICE,
        quantity: TickLayout => QUANTITY,
        purchasing_power: TickLayout => PURCHASING_POWER,
    }
);

impl BidTerms {
    pub const QUANTITY_LOW: usize = Self::QUANTITY + TickLayout::LOW;
    pub const QUANTITY_HIGH: usize = Self::QUANTITY + TickLayout::HIGH;
    pub const POWER_LOW: usize = Self::PURCHASING_POWER + TickLayout::LOW;
    pub const POWER_HIGH: usize = Self::PURCHASING_POWER + TickLayout::HIGH;
}

word_layout!(
    pub struct BidRecord {
        buyer: u32 => BUYER,
        x: u32 => X,
        y: u32 => Y,
        terms: BidTerms => TERMS,
    }
);

pub struct ProducerBids {
    pub firms: CubeTensor,
    pub bids: CubeTensor,
    pub sellers: CubeTensor,
    pub offers: CubeTensor,
    pub deliveries: CubeTensor,
    pub collection: CubeTensor,
    pub count: usize,
}

impl ProducerBids {
    pub fn new(
        device: &Device,
        actors: &ActorRows,
        map_size: u32,
        networks: CommercialNetworks,
        brokers: &BrokerDirectory,
        ring: u32,
    ) -> Self {
        let height = map_size.div_ceil(BID_ROWS);
        let mut firms: Vec<_> = match networks {
            CommercialNetworks::Enabled | CommercialNetworks::Information => {
                brokers.actors.iter().map(|&id| id as usize).collect()
            }
            CommercialNetworks::Disabled | CommercialNetworks::Relationships => {
                actors.firm_indices().collect()
            }
        };
        firms.sort_by_cached_key(|&firm| {
            let position = actors.at(firm).position;
            (position.y / height, position.x, firm)
        });
        let count = firms.len();
        let prefix = BID_COLUMNS * count + BID_BORDER_WORDS;
        let blocks = count.div_ceil(device.workgroup() as usize);
        let layout = parallel::ScanHierarchy::new(prefix + count, blocks, device.workgroup(), 1);
        let mut bids = vec![0; layout.end];
        let borders = &mut bids[BID_COLUMNS * count..][..BID_BORDERS];
        for &firm in &firms {
            let row = actors.at(firm).position.y / height;
            borders[row as usize + 1] += 1;
        }
        for row in 1..borders.len() {
            borders[row] += borders[row - 1];
        }
        let directory = firms
            .into_iter()
            .map(|firm| firm as u32)
            .collect::<Vec<_>>();
        Self {
            firms: device.record_tensor(&directory),
            bids: device.tensor(&bids),
            sellers: device.empty(actors.len().max(1)),
            offers: device.empty(ScatterGroups::words(actors.len(), 2 * actors.len())),
            deliveries: device.empty(ScatterGroups::words(actors.len(), 2 * actors.len())),
            collection: device.tensor(&vec![0; 2 * count.max(1) * (1 + ring as usize)]),
            count,
        }
    }
}
