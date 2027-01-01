pub mod binomial;
mod chance;
mod forming;
mod logarithm;
mod matching;
mod ranks;
mod split;
mod spread;
#[cfg(test)]
mod tests;

pub use bad_econ_words::attributes::{Attribute, Tie, attributes};
pub use chance::{picked, turnout};
pub use forming::{Each, Fineness, GroupMembers, GroupSize, Groups, Member};
pub use matching::{Engagements, Grouping, Regrouping, Role, Room, Transfers, alike, regroup};
pub use ranks::{
    Exchangeable, Portions, PortionsExpand, RankedItem, RankedItemExpand, RankedRecord, Ranks,
};
pub use split::{Adjustment, Split};
pub use spread::{Layer, Parted, Portrait, Reach, Repartition, Shape, Spread};
