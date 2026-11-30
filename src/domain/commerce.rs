use super::Good;

pub(crate) const PORTFOLIO_SLOTS: usize = 32;
pub(crate) const RELATIONSHIPS_PER_GOOD: u32 = 4;
pub(crate) const RELATIONSHIP_WORDS: usize = 7;
const LEGACY_RELATIONSHIP_WORDS: usize = 5;
pub(crate) const LEGACY_PORTFOLIO_WORDS: usize =
    PORTFOLIO_HEADER + PORTFOLIO_SLOTS * LEGACY_RELATIONSHIP_WORDS;
pub(crate) const PORTFOLIO_HEADER: usize = 4;
pub(crate) const PORTFOLIO_WORDS: usize = PORTFOLIO_HEADER + PORTFOLIO_SLOTS * RELATIONSHIP_WORDS;

pub(crate) fn migrate(values: &[u64], actors: usize, first_firm: usize, base: usize) -> Vec<u32> {
    let mut history = vec![0; (actors - first_firm) * PORTFOLIO_WORDS];
    for buyer in first_firm..actors {
        let row = (buyer - first_firm) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
        for index in 0..Good::COUNT {
            let key = values[(base + index) * actors + buyer];
            let volume = values[(base + Good::COUNT + index) * actors + buyer];
            if volume > 0 {
                let slot = row + index * RELATIONSHIP_WORDS;
                history[slot..slot + RELATIONSHIP_WORDS].copy_from_slice(&[
                    index as u32 + 1,
                    key as u32,
                    (key >> 32) as u32,
                    volume as u32,
                    (volume >> 32) as u32,
                    0,
                    0,
                ]);
            }
        }
    }
    history
}

pub(crate) fn migrate_portfolio(history: &[u32]) -> Vec<u32> {
    let mut migrated = Vec::with_capacity(history.len() / LEGACY_PORTFOLIO_WORDS * PORTFOLIO_WORDS);
    for row in history.chunks_exact(LEGACY_PORTFOLIO_WORDS) {
        migrated.extend_from_slice(&row[..PORTFOLIO_HEADER]);
        for relationship in row[PORTFOLIO_HEADER..].chunks_exact(LEGACY_RELATIONSHIP_WORDS) {
            migrated.extend_from_slice(relationship);
            migrated.extend([0, 0]);
        }
    }
    migrated
}
