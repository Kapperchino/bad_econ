use super::*;

#[derive(CubeType)]
pub struct RegionalCapacity {
    first_field: u32,
    field_stride: u32,
    row: u32,
}

#[cube]
impl RegionalCapacity {
    pub(super) fn new(terms: &RailTerms, region: u32) -> Self {
        RegionalCapacity {
            first_field: terms.first_block + region / terms.block_rows,
            field_stride: terms.blocks,
            row: region % terms.block_rows,
        }
    }

    fn field(&self, config: &EconomyConfig, #[comptime] field: RailCapacityField) -> LedgerField {
        LedgerField::rail(
            config,
            self.first_field + comptime!(field as u32) * self.field_stride,
        )
    }

    pub(super) fn value(&self, ledger: &Ledger<'_>, #[comptime] field: RailCapacityField) -> Ticks {
        ledger.value_at(self.field(ledger.config, comptime!(field)), self.row)
    }

    pub(super) fn level(&self, ledger: &Ledger<'_>) -> u32 {
        self.value(ledger, comptime!(RailCapacityField::Level))
            .extract(LOW_WORD)
    }

    pub(super) fn set(
        &self,
        ledger: &mut Ledger<'_>,
        #[comptime] field: RailCapacityField,
        value: Ticks,
    ) {
        let field = self.field(ledger.config, comptime!(field));
        ledger.set_at(field, self.row, value);
    }
}
