use super::buffers::{DeviceEconomy, EconomyTensors};
use super::clock::Clock;
use super::faults::FaultControl;
use super::host::EconomyHost;
use super::recovery::Recovery;
use super::shape::LedgerShape;
use bad_econ_compute::{
    Device,
    storage::layout::{TICK_WORDS, decode},
};
use bad_econ_domain::{
    ColumnIndex, Legislation, Scenario, ShopDiscovery, State, network::ColumnReader,
};
use burn_wgpu::CubeTensor;
use std::ops::Range;

pub struct LedgerColumns<'a> {
    pub device: &'a Device,
    pub state: &'a CubeTensor,
    pub shape: LedgerShape,
}

impl ColumnReader for LedgerColumns<'_> {
    fn column(&mut self, column: ColumnIndex, rows: Range<usize>) -> anyhow::Result<Vec<u64>> {
        let held = self.shape.held(column, rows.clone());
        let stored = self
            .shape
            .cell(column, held.start)
            .filter(|_| !held.is_empty())
            .map(|cell| {
                self.device
                    .read_range(self.state, cell * TICK_WORDS, held.len() * TICK_WORDS)
                    .map(|words| decode(&words))
            })
            .transpose()?
            .unwrap_or_default();
        Ok(std::iter::repeat_n(0, rows.len() - stored.len())
            .chain(stored)
            .collect())
    }
}

pub struct World {
    pub scenario: Scenario,
    pub device: Device,
    pub metadata: State,
    pub clock: Clock,
    pub economy: EconomyTensors,
    pub recovery: Recovery,
}

impl World {
    pub fn gpu(&self) -> DeviceEconomy<'_> {
        self.economy.view(&self.device)
    }

    pub fn read_column(
        &self,
        column: impl Into<ColumnIndex>,
        rows: Range<usize>,
    ) -> anyhow::Result<Vec<u64>> {
        LedgerColumns {
            device: &self.device,
            state: &self.economy.state,
            shape: self.economy.config.shape(),
        }
        .column(column.into(), rows)
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn state_words(&self, values: &[u64]) -> Vec<u32> {
        let cells = self
            .economy
            .config
            .shape()
            .store(values, self.metadata.actors.len())
            .expect("a storable state");
        bytemuck::cast_slice(&cells).to_vec()
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn write_state(&self, values: &[u64]) {
        self.device
            .write(&self.economy.state, &self.state_words(values));
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn read_state(&self) -> anyhow::Result<Vec<u64>> {
        let cells = decode(&self.device.read(&self.economy.state)?);
        Ok(self
            .economy
            .config
            .shape()
            .load(&cells, self.metadata.actors.len()))
    }

    pub fn hosted(&self) -> anyhow::Result<EconomyHost<'_>> {
        Ok(self
            .gpu()
            .hosted(&self.economy.control, self.clock.kernel_day()?))
    }

    pub fn set_shop_discovery(&mut self, discovery: ShopDiscovery) {
        self.metadata.shop_discovery = discovery;
        self.economy.config.shop_discovery = discovery.per_mille();
    }

    pub fn legislation(&self) -> Legislation {
        self.metadata.bill.unwrap_or(self.metadata.legislation)
    }

    pub fn enact(&mut self, legislation: Legislation) {
        self.metadata.bill = (legislation != self.metadata.legislation).then_some(legislation);
    }

    pub fn open_session(&mut self) {
        self.economy.config.legislation = self.legislation();
    }

    pub fn close_session(&mut self) {
        self.metadata.legislation = self.economy.config.legislation;
        self.metadata.bill = None;
    }

    pub fn reopen_books(&mut self) {
        self.economy.config.legislation = self.metadata.legislation;
    }

    pub fn faults(&self) -> FaultControl<'_> {
        FaultControl::new(self)
    }
}
