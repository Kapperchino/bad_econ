use crate::{Good, Identity};
use anyhow::{Context, Result, anyhow};
use sha2::{Digest, Sha256};

pub const SCALE: u64 = 1_000;
pub const PRICE_LIMIT: u32 = (1 << 24) - 1;
pub const PROFILE: &str = "DeterministicV1";
pub const PRICE_TABLE: [u32; 65] = [
    951230, 952717, 954207, 955699, 957194, 958691, 960190, 961691, 963195, 964701, 966210, 967720,
    969234, 970749, 972267, 973788, 975310, 976836, 978363, 979893, 981425, 982960, 984497, 986036,
    987578, 989123, 990669, 992218, 993770, 995324, 996880, 998439, 1000000, 1001564, 1003130,
    1004699, 1006270, 1007844, 1009420, 1010998, 1012579, 1014162, 1015748, 1017337, 1018927,
    1020521, 1022117, 1023715, 1025316, 1026919, 1028525, 1030133, 1031744, 1033357, 1034973,
    1036592, 1038212, 1039836, 1041462, 1043091, 1044722, 1046355, 1047992, 1049630, 1051272,
];

pub fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).context("resource overflow")
}
pub(crate) fn accumulate(total: &mut u64, amount: u64) -> Result<()> {
    *total = add(*total, amount)?;
    Ok(())
}
pub fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).context("resource product overflow")
}
pub fn floor_ratio(a: u64, b: u64, divisor: u64) -> Result<u64> {
    match divisor {
        0 => Err(anyhow!("zero divisor")),
        d => u64::try_from(u128::from(a) * u128::from(b) / u128::from(d)).context("ratio overflow"),
    }
}
pub fn forecast(old: u64, sales: u64, unfilled: u64, weight: u64) -> Result<u64> {
    let signal = add(sales, unfilled)?;
    let numerator = u128::from(old)
        * u128::from(SCALE.checked_sub(weight).context("invalid weight")?)
        + u128::from(signal) * u128::from(weight);
    u64::try_from(numerator / u128::from(SCALE)).context("forecast overflow")
}
pub fn table_hash() -> String {
    hex(&Sha256::digest(
        PRICE_TABLE.map(u32::to_le_bytes).as_flattened(),
    ))
}
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|&byte| {
            [
                char::from(DIGITS[usize::from(byte >> 4)]),
                char::from(DIGITS[usize::from(byte & 15)]),
            ]
        })
        .collect()
}

enumerated! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawPurpose {
    ActorPosition,
    HouseholdLiquidity,
    ResourcePatch,
    ResourceRegion,
    EntrepreneurialInterest,
    ResourcePosition,
    ExpansionDisposition,
    HiringTerm,
    OwnerStubbornness,
    SettlementRotation,
    CartageRotation,
}
}

impl DrawPurpose {
    pub const fn word(self) -> u32 {
        match self {
            Self::ActorPosition => 0,
            Self::HouseholdLiquidity => 1,
            Self::ResourceRegion => 2,
            Self::ResourcePosition => 3,
            Self::HiringTerm => 4,
            Self::OwnerStubbornness => 5,
            Self::ResourcePatch => 6,
            Self::EntrepreneurialInterest => 7,
            Self::ExpansionDisposition => 8,
            Self::SettlementRotation => 0x5e771e,
            Self::CartageRotation => 0x63617274,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DrawSubject {
    Actor(Identity),
    Good(Good),
    Market,
}
impl DrawSubject {
    fn word(self) -> u64 {
        match self {
            Self::Actor(identity) => identity.0,
            Self::Good(good) => good as u64,
            Self::Market => 0,
        }
    }
}
impl From<Identity> for DrawSubject {
    fn from(identity: Identity) -> Self {
        Self::Actor(identity)
    }
}
impl From<Good> for DrawSubject {
    fn from(good: Good) -> Self {
        Self::Good(good)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DrawKey {
    pub seed: u64,
    pub day: u64,
    pub phase: u32,
    pub subject: DrawSubject,
    pub purpose: DrawPurpose,
    pub index: u64,
}
impl DrawKey {
    pub fn opening(seed: u64, subject: impl Into<DrawSubject>, purpose: DrawPurpose) -> Self {
        Self {
            seed,
            day: 0,
            phase: 0,
            subject: subject.into(),
            purpose,
            index: 0,
        }
    }
    pub fn draw(self) -> u64 {
        let mut hash = Sha256::new();
        hash.update(b"bad-econ/draw/DeterministicV1\0");
        hash.update(self.seed.to_le_bytes());
        hash.update(self.day.to_le_bytes());
        hash.update(self.phase.to_le_bytes());
        hash.update(self.subject.word().to_le_bytes());
        hash.update(self.purpose.word().to_le_bytes());
        hash.update(self.index.to_le_bytes());
        let bytes = hash.finalize();
        u64::from_le_bytes(bytes[..8].try_into().expect("SHA-256 has 32 bytes"))
    }
}

#[cfg(test)]
mod tests {
    use super::DrawPurpose;
    use std::collections::HashSet;

    #[test]
    fn every_draw_purpose_has_its_own_stream_word() {
        let words = DrawPurpose::ALL
            .into_iter()
            .map(DrawPurpose::word)
            .collect::<HashSet<_>>();
        assert_eq!(words.len(), DrawPurpose::ALL.len());
    }
}
