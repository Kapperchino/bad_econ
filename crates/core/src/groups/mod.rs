mod forming;
mod matching;
mod split;
#[cfg(test)]
mod tests;

pub use bad_econ_words::attributes::{Attribute, Tie, attributes};
pub use forming::{Each, Fineness, GroupMembers, GroupSize, Groups, Member};
pub use matching::{Engagements, Grouping, Regrouping, Role, Room, Transfers, alike, regroup};
pub use split::Split;
