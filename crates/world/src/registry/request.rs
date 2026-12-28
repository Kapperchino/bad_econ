use bad_econ_compute::storage::layout::NO_ACTOR;
use bad_econ_domain::Good;
use bad_econ_domain::enumerated;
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
        Part = 13,
        Shrink = 14,
        Join = 15,
        Rehouse = 16,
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
    Part(usize),
    Shrink(u32),
    Join(usize),
    Malformed,
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
            (Some(RequestKind::Part | RequestKind::Rehouse), Some(row)) => Request::Part(row),
            (Some(RequestKind::Shrink), _) => Request::Shrink(self.payload()),
            (Some(RequestKind::Join), Some(row)) => Request::Join(row),
            (
                Some(
                    RequestKind::Move
                    | RequestKind::Invest
                    | RequestKind::Purchase
                    | RequestKind::Part
                    | RequestKind::Rehouse
                    | RequestKind::Join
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
        KernelRequest::new(kind, row + 1)
    }

    pub fn bare(#[comptime] kind: RequestKind) -> KernelRequest {
        KernelRequest::new(kind, 0u32)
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

    pub fn places(&self) -> u32 {
        self.bits - comptime!(RequestKind::Expand.bits())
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
    use bad_econ_core::{system, table, testing::run_cases};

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
        assert_eq!(RequestKind::from_code(17), None);
        assert_eq!(RequestWord::from_bits(17 << 24).kind(), None);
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
            RequestWord::new(RequestKind::Shrink, 5).decode(),
            Request::Shrink(5)
        );
        assert_eq!(
            RequestWord::targeting(RequestKind::Join, 3).decode(),
            Request::Join(3)
        );
        assert_eq!(
            RequestWord::bare(RequestKind::Join).decode(),
            Request::Malformed
        );
        assert_eq!(
            RequestWord::from_bits(17 << 24).decode(),
            Request::Malformed
        );
    }

    #[table]
    pub struct Encoding {
        row: u32,
        invest: u32,
        expand: u32,
        close: u32,
        separate: u32,
        kind: u32,
        payload: u32,
        target: u32,
        moves: bool,
        arrives: bool,
    }

    #[system(over = Encoding)]
    fn encode_requests(mut encoding: EncodingRow) {
        let row = encoding.row();
        encoding.set_invest(KernelRequest::targeting(RequestKind::Invest, row).bits());
        encoding.set_expand(KernelRequest::new(RequestKind::Expand, row).bits());
        encoding.set_close(KernelRequest::bare(RequestKind::Close).bits());
        encoding.set_separate(KernelRequest::household(HouseholdSplit::SeparateOwner).bits());
        let decoded = KernelRequest::load(KernelRequest::targeting(RequestKind::Move, row).bits());
        encoding.set_kind(decoded.kind());
        encoding.set_payload(decoded.payload());
        encoding.set_target(decoded.target());
        encoding.set_moves(decoded.is(RequestKind::Move));
        encoding.set_arrives(decoded.is(RequestKind::Arrive));
    }

    #[test]
    fn kernel_requests_encode_the_host_request_words_on_gpu() -> anyhow::Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let rows = [0u32, 1, 63, 0x00ff_fffe];
        let encodings = run_cases::<Encoding, _>(
            &device,
            rows,
            |encodings, at, row| encodings.set_row(at, row),
            encode_requests,
        )?;
        for (at, row) in rows.into_iter().enumerate() {
            let target = RequestWord::targeting(RequestKind::Move, row as usize);
            assert_eq!(
                encodings.invest(at),
                RequestWord::targeting(RequestKind::Invest, row as usize).bits()
            );
            assert_eq!(
                encodings.expand(at),
                RequestWord::new(RequestKind::Expand, row).bits()
            );
            assert_eq!(
                encodings.close(at),
                RequestWord::bare(RequestKind::Close).bits()
            );
            assert_eq!(
                encodings.separate(at),
                RequestWord::household(HouseholdSplit::SeparateOwner).bits()
            );
            assert_eq!(encodings.kind(at), target.code());
            assert_eq!(encodings.payload(at), target.payload());
            assert_eq!(encodings.target(at), row);
            assert!(encodings.moves(at));
            assert!(!encodings.arrives(at));
        }
        Ok(())
    }
}
