use crate::domain::{ActorKind, Field, Good, State, StateColumn};

pub(super) struct TransferableAssets;

impl TransferableAssets {
    fn holdings() -> impl Iterator<Item = StateColumn> {
        std::iter::once(StateColumn::from(Field::Cash))
            .chain(Good::ALL.map(|good| StateColumn::from(Field::inventory(good))))
    }

    fn deliveries(ring: usize) -> impl Iterator<Item = StateColumn> {
        let shipments = Good::ALL.into_iter().flat_map(move |good| {
            (0..ring).map(move |slot| StateColumn::Shipment { good, slot, ring })
        });
        let cartage = Good::ALL.into_iter().flat_map(move |good| {
            (0..ring).map(move |days| StateColumn::Cartage { good, days, ring })
        });
        shipments.chain(cartage)
    }

    pub fn household() -> impl Iterator<Item = StateColumn> {
        Self::holdings().chain([Field::LandPlots, Field::CropWork].map(StateColumn::from))
    }

    pub fn liquidation(ring: usize) -> impl Iterator<Item = StateColumn> {
        Self::holdings()
            .chain(
                [Field::LandPlots, Field::CropWork, Field::InstalledCapital].map(StateColumn::from),
            )
            .chain(Self::deliveries(ring))
    }

    pub fn estate(ring: usize) -> impl Iterator<Item = StateColumn> {
        Self::holdings()
            .chain(
                [
                    Field::Transit,
                    Field::RoadFreight,
                    Field::CartagePayable,
                    Field::DeliveryEscrow,
                    Field::LandPlots,
                    Field::CropWork,
                    Field::InstalledCapital,
                ]
                .map(StateColumn::from),
            )
            .chain(Good::ALL.map(StateColumn::Transit))
            .chain(Self::deliveries(ring))
    }

    pub fn is_land(column: StateColumn) -> bool {
        matches!(
            column,
            StateColumn::Field(Field::LandPlots | Field::CropWork)
        )
    }
}

pub(super) fn forfeit_land(state: &mut State, actor: usize) {
    state.set(Field::LandPlots, actor, 0);
    state.set(Field::CropWork, actor, 0);
}

pub(super) struct SiteBook {
    cash: u64,
    stock: u64,
    price: u64,
    installed: u64,
}

impl SiteBook {
    pub fn read(state: &State, site: usize) -> Self {
        let stock = match state.actors.kind(site) {
            ActorKind::Household => state.get(Field::Cash, site),
            ActorKind::Firm(good) => state.get(StateColumn::Inventory(good), site),
        };
        Self {
            cash: state.get(Field::Cash, site),
            stock,
            price: state.get(Field::Price, site),
            installed: state.get(Field::InstalledCapital, site),
        }
    }

    pub fn acquisition_assets(&self, capacity: i128) -> i128 {
        i128::from(self.cash)
            + i128::from(self.stock) * i128::from(self.price)
            + 100 * (capacity + i128::from(self.installed))
    }

    pub fn book_value(&self) -> u128 {
        u128::from(self.cash)
            + u128::from(self.installed) * 100
            + u128::from(self.stock) * u128::from(self.price)
    }
}
