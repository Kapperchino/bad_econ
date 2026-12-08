use bad_econ_domain::{
    ActorKind, ColumnIndex, Field, Good, LayoutColumn, State, StateColumn, StateLayout,
};

pub(super) struct TransferableAssets;

impl TransferableAssets {
    fn holdings() -> impl Iterator<Item = ColumnIndex> {
        std::iter::once(ColumnIndex::from(Field::Cash))
            .chain(Good::ALL.map(|good| ColumnIndex::from(Field::inventory(good))))
    }

    fn deliveries(layout: StateLayout) -> impl Iterator<Item = ColumnIndex> {
        let shipments = Good::ALL.into_iter().flat_map(move |good| {
            (0..layout.ring()).map(move |slot| layout.column(LayoutColumn::Shipment { good, slot }))
        });
        let cartage = Good::ALL.into_iter().flat_map(move |good| {
            (0..layout.ring()).map(move |days| layout.column(LayoutColumn::Cartage { good, days }))
        });
        shipments.chain(cartage)
    }

    pub fn household() -> impl Iterator<Item = ColumnIndex> {
        Self::holdings().chain([Field::LandPlots, Field::CropWork].map(ColumnIndex::from))
    }

    pub fn liquidation(layout: StateLayout) -> impl Iterator<Item = ColumnIndex> {
        Self::holdings()
            .chain(
                [Field::LandPlots, Field::CropWork, Field::InstalledCapital].map(ColumnIndex::from),
            )
            .chain(Self::deliveries(layout))
    }

    pub fn estate(layout: StateLayout) -> impl Iterator<Item = ColumnIndex> {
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
                .map(ColumnIndex::from),
            )
            .chain(Good::ALL.map(|good| ColumnIndex::from(StateColumn::Transit(good))))
            .chain(Self::deliveries(layout))
    }

    pub fn is_land(column: ColumnIndex) -> bool {
        [Field::LandPlots, Field::CropWork]
            .map(ColumnIndex::from)
            .contains(&column)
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
