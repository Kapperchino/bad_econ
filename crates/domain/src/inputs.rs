use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "InputTicksDocument", into = "InputTicksDocument")]
pub struct InputTicks([u32; 2]);

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
enum InputTicksDocument {
    Each(u32),
    Slots([u32; 2]),
}

impl From<InputTicksDocument> for InputTicks {
    fn from(document: InputTicksDocument) -> Self {
        match document {
            InputTicksDocument::Each(ticks) => Self::each(ticks),
            InputTicksDocument::Slots(slots) => Self(slots),
        }
    }
}

impl From<InputTicks> for InputTicksDocument {
    fn from(ticks: InputTicks) -> Self {
        match ticks.0 {
            [first, second] if first == second => Self::Each(first),
            slots => Self::Slots(slots),
        }
    }
}

impl InputTicks {
    pub const NONE: Self = Self([0, 0]);

    pub const fn each(ticks: u32) -> Self {
        Self([ticks, ticks])
    }

    pub const fn slots(first: u32, second: u32) -> Self {
        Self([first, second])
    }

    pub const fn first(self) -> u32 {
        self.0[0]
    }

    pub const fn second(self) -> u32 {
        self.0[1]
    }

    pub const fn into_array(self) -> [u32; 2] {
        self.0
    }

    pub fn map(self, scale: impl Fn(u32) -> u32) -> Self {
        Self(self.0.map(scale))
    }

    pub fn largest(self) -> u32 {
        self.first().max(self.second())
    }

    pub fn is_none(self) -> bool {
        self == Self::NONE
    }
}
