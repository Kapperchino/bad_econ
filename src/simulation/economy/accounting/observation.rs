use crate::simulation::{economy::*, storage::state::LedgerExpand};

#[cube]
pub(in crate::simulation::economy) fn wealth_bin<L: ReadLedger>(
    ledger: &L,
    actor: u32,
    members: u32,
) -> u32 {
    let cash = divide(ledger.value(Field::Cash, actor), max(members, 1));
    let high = cash.extract(HIGH_WORD);
    let bits = select(
        high > 0,
        TICK_BITS - high.leading_zeros(),
        WORD_BITS - cash.extract(LOW_WORD).leading_zeros(),
    );
    min(bits, SummaryLayout::WEALTH_BINS as u32 - 1)
}

#[cube]
pub(in crate::simulation::economy) fn histogram_region(
    actors: &ActorTable,
    config: &EconomyConfig,
    actor: u32,
) -> u32 {
    let side = SummaryLayout::REGION_SIDE as u32;
    let x = actors.x(actor) * side / config.map_size;
    let y = actors.y(actor) * side / config.map_size;
    y * side + x
}

#[cube]
impl<'a> Ledger<'a> {
    pub(in crate::simulation::economy) fn inspect(
        &self,
        proposals: &mut Words,
        parameters: &EconomyParameters,
        id: u32,
    ) {
        if id < self.config.fields {
            store(proposals, id, self.value_at(id, parameters.offset));
        }
    }
}
