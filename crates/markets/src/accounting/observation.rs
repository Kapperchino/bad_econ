use crate::*;

#[cube]
pub(crate) fn wealth_bin(ledger: &Ledger<'_>, actor: u32, members: u32) -> u32 {
    let cash = divide(ledger.value(Field::Cash, actor), max(members, 1));
    let high = cash.extract(HIGH_WORD);
    let bits = select(
        high > 0,
        TICK_BITS - high.leading_zeros(),
        WORD_BITS - cash.extract(LOW_WORD).leading_zeros(),
    );
    min(bits, comptime!(HistogramLayout::REGION_BINS - 1))
}

#[cube]
pub(crate) fn histogram_region(actors: &ActorTable, config: &EconomyConfig, actor: u32) -> u32 {
    let side = comptime!(regions::SIDE as u32);
    let x = actors.x(actor) * side / config.map_size;
    let y = actors.y(actor) * side / config.map_size;
    y * side + x
}
