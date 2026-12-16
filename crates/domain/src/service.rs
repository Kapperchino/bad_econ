use crate::Good;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Service {
    Construction,
    Haulage,
}

impl Service {
    pub const ALL: [Self; 2] = [Self::Construction, Self::Haulage];

    pub const fn provider(self) -> Good {
        match self {
            Self::Construction => Good::Construction,
            Self::Haulage => Good::Railway,
        }
    }

    pub fn of(good: Good) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|service| service.provider() == good)
    }
}
