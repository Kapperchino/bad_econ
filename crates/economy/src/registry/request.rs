use bad_econ_compute::storage::layout::NO_ACTOR;
use bad_econ_domain::Good;
use bad_econ_domain::enumerated;
use bytemuck::{Pod, Zeroable};
use cubecl::prelude::*;

enumerated! {
    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum RequestKind {
        Produce = 0,
        Household = 1,
        Move = 2,
        Arrive = 3,
        Close = 4,
        Estate = 5,
        Expand = 6,
        Invest = 7,
        ProducerEntry = 8,
        DistributorEntry = 9,
        WageDependency = 10,
        Purchase = 11,
        StoreEntry = 12,
    }
}

impl RequestKind {
    pub const fn code(self) -> u32 {
        self as u32
    }

    pub const fn bits(self) -> u32 {
        self.code() << RequestWord::KIND_SHIFT
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.code() == code)
    }

    pub const fn is_sourced_entry(self) -> bool {
        matches!(
            self,
            Self::ProducerEntry | Self::DistributorEntry | Self::StoreEntry
        )
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HouseholdSplit {
    Form = 1,
    SeparateOwner = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    None,
    Produce(Good),
    Household,
    Move(usize),
    Arrive,
    Close,
    Estate,
    Expand(u32),
    Invest(usize),
    SourcedEntry(usize),
    WageDependency,
    Purchase(usize),
    Malformed,
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct RequestWord(u32);

impl RequestWord {
    pub const NONE: Self = Self(0);
    pub const KIND_SHIFT: u32 = 24;
    pub const PAYLOAD_MASK: u32 = (1 << Self::KIND_SHIFT) - 1;

    pub const fn new(kind: RequestKind, payload: u32) -> Self {
        Self(kind.bits() + payload)
    }

    #[cfg(any(test, feature = "testing"))]
    pub const fn bare(kind: RequestKind) -> Self {
        Self(kind.bits())
    }

    #[cfg(any(test, feature = "testing"))]
    pub const fn targeting(kind: RequestKind, row: usize) -> Self {
        Self::new(kind, row as u32 + 1)
    }

    #[cfg(any(test, feature = "testing"))]
    pub const fn produce(good: Good) -> Self {
        Self::new(RequestKind::Produce, good as u32)
    }

    pub const fn household(split: HouseholdSplit) -> Self {
        Self::new(RequestKind::Household, split as u32)
    }

    #[cfg(any(test, feature = "testing"))]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn code(self) -> u32 {
        self.0 >> Self::KIND_SHIFT
    }

    pub fn kind(self) -> Option<RequestKind> {
        RequestKind::from_code(self.code())
    }

    pub fn decode(self) -> Request {
        match (self.kind(), self.checked_target()) {
            (Some(RequestKind::Produce), None) => Request::None,
            (Some(RequestKind::Produce), Some(_)) => {
                Good::try_from(self.payload()).map_or(Request::Malformed, Request::Produce)
            }
            (Some(RequestKind::Household), _) => Request::Household,
            (Some(RequestKind::Move), Some(row)) => Request::Move(row),
            (Some(RequestKind::Arrive), _) => Request::Arrive,
            (Some(RequestKind::Close), _) => Request::Close,
            (Some(RequestKind::Estate), _) => Request::Estate,
            (Some(RequestKind::Expand), _) => Request::Expand(self.payload()),
            (Some(RequestKind::Invest), Some(row)) => Request::Invest(row),
            (
                Some(
                    RequestKind::ProducerEntry
                    | RequestKind::DistributorEntry
                    | RequestKind::StoreEntry,
                ),
                Some(row),
            ) => Request::SourcedEntry(row),
            (Some(RequestKind::WageDependency), _) => Request::WageDependency,
            (Some(RequestKind::Purchase), Some(row)) => Request::Purchase(row),
            (
                Some(
                    RequestKind::Move
                    | RequestKind::Invest
                    | RequestKind::Purchase
                    | RequestKind::ProducerEntry
                    | RequestKind::DistributorEntry
                    | RequestKind::StoreEntry,
                ),
                None,
            )
            | (None, _) => Request::Malformed,
        }
    }

    pub const fn is(self, kind: RequestKind) -> bool {
        self.code() == kind.code()
    }

    pub const fn is_some(self) -> bool {
        self.0 > 0
    }

    pub const fn payload(self) -> u32 {
        self.0 & Self::PAYLOAD_MASK
    }

    pub const fn checked_target(self) -> Option<usize> {
        (self.payload() as usize).checked_sub(1)
    }

    pub const fn retarget(self, row: usize) -> Self {
        Self((self.0 & !Self::PAYLOAD_MASK) + row as u32 + 1)
    }

    pub const fn produces_good(self) -> bool {
        self.0 >= 1 && self.0 <= Good::COUNT as u32
    }

    pub fn is_sourced_entry(self) -> bool {
        self.kind().is_some_and(RequestKind::is_sourced_entry)
    }

    pub fn enters_enterprise(self) -> bool {
        self.produces_good() || self.is_sourced_entry()
    }
}

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
pub struct KernelRequest {
    bits: u32,
}

#[cube]
impl KernelRequest {
    pub fn new(#[comptime] kind: RequestKind, payload: u32) -> KernelRequest {
        KernelRequest {
            bits: comptime!(kind.bits()) + payload,
        }
    }

    pub fn targeting(#[comptime] kind: RequestKind, row: u32) -> KernelRequest {
        KernelRequest {
            bits: comptime!(kind.bits()) + row + 1,
        }
    }

    pub fn bare(#[comptime] kind: RequestKind) -> KernelRequest {
        KernelRequest {
            bits: comptime!(kind.bits()),
        }
    }

    pub fn household(#[comptime] split: HouseholdSplit) -> KernelRequest {
        KernelRequest {
            bits: comptime!(RequestWord::household(split).bits()),
        }
    }

    pub fn load(bits: u32) -> KernelRequest {
        KernelRequest { bits }
    }

    pub fn none() -> KernelRequest {
        KernelRequest { bits: 0u32 }
    }

    pub fn is_none(&self) -> bool {
        self.bits == 0
    }

    pub fn produces_good(&self) -> bool {
        self.bits > 0 && self.bits <= comptime!(Good::COUNT as u32)
    }

    pub fn is_sourced_entry(&self) -> bool {
        self.is(RequestKind::ProducerEntry)
            || self.is(RequestKind::DistributorEntry)
            || self.is(RequestKind::StoreEntry)
    }

    pub fn enters_enterprise(&self) -> bool {
        self.produces_good() || self.is_sourced_entry()
    }

    pub fn bits(&self) -> u32 {
        self.bits
    }

    pub fn kind(&self) -> u32 {
        self.bits >> comptime!(RequestWord::KIND_SHIFT)
    }

    pub fn payload(&self) -> u32 {
        self.bits & comptime!(RequestWord::PAYLOAD_MASK)
    }

    pub fn target(&self) -> u32 {
        let payload = self.payload();
        select(payload > 0, max(payload, 1) - 1, NO_ACTOR)
    }

    pub fn destination(&self, actors: u32) -> u32 {
        let target = self.target();
        select(
            self.is(RequestKind::Move) && target < actors,
            target,
            NO_ACTOR,
        )
    }

    pub fn is(&self, #[comptime] kind: RequestKind) -> bool {
        self.kind() == comptime!(kind.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_compute::storage::tiles::{Row, RowMut};
    use bad_econ_compute::system::{ITEM, ITEM_WORD, Kernel, Partitioning, System, Tiling};
    use cubecl::tile::TileTensor;

    #[test]
    fn request_words_round_trip_kind_payload_and_targets() {
        for kind in RequestKind::ALL {
            for payload in [0, 1, 2, 4097, RequestWord::PAYLOAD_MASK] {
                let word = RequestWord::new(kind, payload);
                assert_eq!(word.bits(), (kind.code() << 24) + payload);
                assert_eq!(word.kind(), Some(kind));
                assert!(word.is(kind));
                assert_eq!(word.payload(), payload);
                assert_eq!(RequestWord::from_bits(word.bits()), word);
                assert_eq!(
                    word.checked_target(),
                    payload.checked_sub(1).map(|row| row as usize)
                );
            }
            for row in [0usize, 1, 31, 0x00ff_fffe] {
                let word = RequestWord::targeting(kind, row);
                assert_eq!(word.bits(), (kind.code() << 24) + row as u32 + 1);
                assert_eq!(word.checked_target(), Some(row));
                assert_eq!(word.retarget(7), RequestWord::targeting(kind, 7));
            }
            assert_eq!(RequestWord::bare(kind), RequestWord::new(kind, 0));
        }
        assert_eq!(RequestKind::from_code(13), None);
        assert_eq!(RequestWord::from_bits(13 << 24).kind(), None);
        assert_eq!(
            RequestWord::household(HouseholdSplit::Form).bits(),
            0x0100_0001
        );
        assert_eq!(
            RequestWord::household(HouseholdSplit::SeparateOwner).bits(),
            0x0100_0002
        );
        assert_eq!(
            RequestWord::bare(RequestKind::WageDependency).bits(),
            10 << 24
        );
        assert!(!RequestWord::NONE.produces_good());
        assert!(RequestWord::produce(Good::Bread).produces_good());
        assert!(RequestWord::produce(Good::Bread).enters_enterprise());
        assert!(RequestWord::targeting(RequestKind::StoreEntry, 3).enters_enterprise());
        assert!(!RequestWord::household(HouseholdSplit::Form).enters_enterprise());
        assert!(!RequestWord::new(RequestKind::Produce, Good::COUNT as u32 + 1).produces_good());
        assert_eq!(RequestWord::NONE.decode(), Request::None);
        assert_eq!(
            RequestWord::produce(Good::Bread).decode(),
            Request::Produce(Good::Bread)
        );
        assert_eq!(
            RequestWord::new(RequestKind::Produce, Good::COUNT as u32 + 1).decode(),
            Request::Malformed
        );
        assert_eq!(
            RequestWord::targeting(RequestKind::Move, 7).decode(),
            Request::Move(7)
        );
        assert_eq!(
            RequestWord::bare(RequestKind::Move).decode(),
            Request::Malformed
        );
        assert_eq!(
            RequestWord::targeting(RequestKind::StoreEntry, 3).decode(),
            Request::SourcedEntry(3)
        );
        assert_eq!(
            RequestWord::new(RequestKind::Expand, 5).decode(),
            Request::Expand(5)
        );
        assert_eq!(
            RequestWord::from_bits(13 << 24).decode(),
            Request::Malformed
        );
    }

    #[derive(CubeType, CubeLaunch)]
    struct ProbeTiles {
        input: TileTensor<'static>,
        output: TileTensor<'static>,
        count: u32,
    }

    struct RequestProbe;

    #[cube]
    impl Kernel for RequestProbe {
        type Input = ProbeTiles;

        fn execute(mut probe: ProbeTiles, space: &Partitioning) {
            let rows = probe.input.tile(space);
            let output = probe.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    if (unit.origin(ITEM) as u32) < probe.count {
                        let row = Row::of(&rows.at(&unit), ITEM_WORD).number(0usize);
                        let mut words = RowMut::of(output.at(&unit));
                        words.set_number(
                            0usize,
                            KernelRequest::targeting(RequestKind::Invest, row).bits(),
                        );
                        words.set_number(
                            1usize,
                            KernelRequest::new(RequestKind::Expand, row).bits(),
                        );
                        words.set_number(2usize, KernelRequest::bare(RequestKind::Close).bits());
                        words.set_number(
                            3usize,
                            KernelRequest::household(HouseholdSplit::SeparateOwner).bits(),
                        );
                        let decoded = KernelRequest::load(
                            KernelRequest::targeting(RequestKind::Move, row).bits(),
                        );
                        words.set_number(4usize, decoded.kind());
                        words.set_number(5usize, decoded.payload());
                        words.set_number(6usize, decoded.target());
                        words.set_number(
                            7usize,
                            u32::cast_from(decoded.is(RequestKind::Move))
                                + 2 * u32::cast_from(decoded.is(RequestKind::Arrive)),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kernel_requests_encode_the_host_request_words_on_gpu() -> anyhow::Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let rows = [0u32, 1, 63, 0x00ff_fffe];
        let input = device.tensor(&rows);
        let output = device.empty(rows.len() * 8);
        RequestProbe::launch_tiled(
            &device,
            Tiling::over(ITEM, rows.len(), device.workgroup()).axis(ITEM_WORD, 8),
            |binder| ProbeTilesLaunch {
                input: binder.bind(&input, &[ITEM, ITEM_WORD], &[rows.len(), 1]),
                output: binder.bind(&output, &[ITEM, ITEM_WORD], &[rows.len(), 8]),
                count: rows.len() as u32,
            },
        );
        let expected = rows
            .iter()
            .flat_map(|&row| {
                let target = RequestWord::targeting(RequestKind::Move, row as usize);
                [
                    RequestWord::targeting(RequestKind::Invest, row as usize).bits(),
                    RequestWord::new(RequestKind::Expand, row).bits(),
                    RequestWord::bare(RequestKind::Close).bits(),
                    RequestWord::household(HouseholdSplit::SeparateOwner).bits(),
                    target.code(),
                    target.payload(),
                    row,
                    1,
                ]
            })
            .collect::<Vec<_>>();
        assert_eq!(device.read(&output)?, expected);
        Ok(())
    }
}
