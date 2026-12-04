use cubecl_ir::prelude::{AnalysisManager, Context, Operation, PassResult, Ptr, Result, pass_name};
use pliron::pass::Pass;

pub struct RemoveStackMoves;

#[pass_name]
impl Pass for RemoveStackMoves {
    fn run(
        &mut self,
        _op: Ptr<Operation>,
        _ctx: &mut Context,
        _analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        Ok(PassResult::default())
    }
}
