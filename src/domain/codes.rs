use super::Field;
use anyhow::{Result, anyhow};

pub trait WordCode: Copy + 'static {
    const NAME: &'static str;
    const ALL: &'static [Self];

    fn word(self) -> u32;

    fn decode(word: u32) -> Result<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|code| code.word() == word)
            .ok_or_else(|| anyhow!("unknown {} word {word}", Self::NAME))
    }

    fn decode_wide(word: u64) -> Result<Self> {
        u32::try_from(word)
            .map_err(|_| anyhow!("unknown {} word {word}", Self::NAME))
            .and_then(Self::decode)
    }

    fn optional(word: u64) -> Result<Option<Self>> {
        match word {
            0 => Ok(None),
            word => Self::decode_wide(word).map(Some),
        }
    }
}

pub trait OrderedCode: WordCode {}

pub trait StateCode: WordCode {
    const FIELD: Field;
}

macro_rules! word_codes {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident = $word:expr),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(u32)]
        $vis enum $name {
            $($(#[$variant_meta])* $variant = $word),+
        }

        impl $name {
            pub const ALL: [Self; [$($name::$variant),+].len()] = [$($name::$variant),+];
        }

        impl $crate::domain::codes::WordCode for $name {
            const NAME: &'static str = stringify!($name);
            const ALL: &'static [Self] = &$name::ALL;

            fn word(self) -> u32 {
                self as u32
            }
        }

        impl From<$name> for u32 {
            fn from(code: $name) -> u32 {
                code as u32
            }
        }

        impl From<$name> for u64 {
            fn from(code: $name) -> u64 {
                u64::from(code as u32)
            }
        }

        impl TryFrom<u32> for $name {
            type Error = anyhow::Error;

            fn try_from(word: u32) -> anyhow::Result<Self> {
                <Self as $crate::domain::codes::WordCode>::decode(word)
            }
        }

        impl TryFrom<u64> for $name {
            type Error = anyhow::Error;

            fn try_from(word: u64) -> anyhow::Result<Self> {
                <Self as $crate::domain::codes::WordCode>::decode_wide(word)
            }
        }
    };
}

pub(crate) use word_codes;
