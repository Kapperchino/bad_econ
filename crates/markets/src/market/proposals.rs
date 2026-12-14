use crate::*;

#[derive(CubeType)]
pub struct MarketProposal {
    pub peer: u32,
    pub quantity: Ticks,
    pub trip: u32,
}

#[cube]
impl MarketProposal {
    pub fn none() -> MarketProposal {
        MarketProposal {
            peer: NO_ACTOR,
            quantity: zero(),
            trip: 0,
        }
    }

    pub fn payroll(economy: &EconomyView<'_>, id: u32) -> Self {
        let quantity = economy.ledger.value(Field::Due, id);
        MarketProposal {
            peer: select(
                equal(quantity, zero()),
                NO_ACTOR,
                economy.ledger.number(Field::Employer, id) - 1,
            ),
            quantity,
            trip: 0,
        }
    }

    pub fn store(&self, proposals: &mut Words, actor: u32) {
        proposals.set(proposal_word(actor, ProposalLayout::ACTOR), self.peer);
        set_proposal_quantity(proposals, actor, self.quantity);
        proposals.set(proposal_word(actor, ProposalLayout::DISTANCE), self.trip);
    }
}
