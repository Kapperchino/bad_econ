use bytemuck::{Pod, Zeroable};
#[cfg(test)]
use std::mem::offset_of;

pub(crate) const DIRECT_LISTINGS: usize = 4;
pub(crate) const LISTING_WORDS: usize = 5;
pub(crate) const STORED_LISTINGS: usize = 4 * DIRECT_LISTINGS;
pub(crate) const CUSTOMER_ZONES: usize = 4;
pub(crate) const SUPPLIER_DEPS: usize = 6;
const PARTNERS: usize = 4;
const PARTNER_WORDS: usize = 3;
const ZONE_DEPENDENCY_WORDS: usize = 6;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RouteBook {
    listings: [[u32; LISTING_WORDS]; STORED_LISTINGS],
    dependencies: [u32; PARTNERS * PARTNER_WORDS],
    partner_dependencies: [[u32; PARTNER_WORDS]; PARTNERS],
    site_dependencies: [[u32; SUPPLIER_DEPS]; DIRECT_LISTINGS],
    zone_dependencies: [[u32; ZONE_DEPENDENCY_WORDS]; CUSTOMER_ZONES],
    mask: u32,
}

const fn words(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

#[cfg(test)]
pub(crate) const DEPENDENCIES: usize = words(offset_of!(RouteBook, dependencies));
#[cfg(test)]
pub(crate) const PARTNER_DEPS: usize = words(offset_of!(RouteBook, partner_dependencies));
#[cfg(test)]
pub(crate) const SITE_DEPS: usize = words(offset_of!(RouteBook, site_dependencies));
#[cfg(test)]
pub(crate) const ZONE_DEPS: usize = words(offset_of!(RouteBook, zone_dependencies));
#[cfg(test)]
pub(crate) const CACHE_MASK: usize = words(offset_of!(RouteBook, mask));
pub(crate) const CACHE_WORDS: usize = words(size_of::<RouteBook>());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_books_keep_their_word_offsets() {
        assert_eq!(
            [
                DEPENDENCIES,
                PARTNER_DEPS,
                SITE_DEPS,
                ZONE_DEPS,
                CACHE_MASK,
                CACHE_WORDS,
            ],
            [80, 92, 104, 128, 152, 153]
        );
    }
}
