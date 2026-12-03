use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(try_from = "u32", into = "u32")]
pub struct PerMille(u32);

impl PerMille {
    pub const SCALE: u32 = 1000;
    pub const ZERO: Self = Self(0);
    pub const WHOLE: Self = Self(Self::SCALE);

    pub const fn literal(value: u32) -> Self {
        assert!(value <= Self::SCALE, "per-mille literal exceeds 1000");
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for PerMille {
    type Error = anyhow::Error;

    fn try_from(value: u32) -> Result<Self> {
        match value <= Self::SCALE {
            true => Ok(Self(value)),
            false => Err(anyhow!("per-mille value {value} exceeds {}", Self::SCALE)),
        }
    }
}

impl From<PerMille> for u32 {
    fn from(value: PerMille) -> Self {
        value.0
    }
}

impl From<PerMille> for u64 {
    fn from(value: PerMille) -> Self {
        u64::from(value.0)
    }
}

macro_rules! policy_document {
    (
        $(#[$meta:meta])*
        pub struct $policy:ident from $(#[$document_meta:meta])* $document:ident {
            $($(#[$field_meta:meta])* pub $field:ident: $ty:ty),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $policy {
            $($(#[$field_meta])* pub $field: $ty),+
        }

        #[derive(serde::Deserialize)]
        $(#[$document_meta])*
        struct $document {
            $($(#[$field_meta])* $field: $ty),+
        }

        impl $document {
            fn policy(self) -> $policy {
                $policy {
                    $($field: self.$field),+
                }
            }
        }
    };
}
pub(crate) use policy_document;
