use super::{NativeExpand, Scope, ShaderPrimitive, instruction::Instruction};
pub trait Iterable: Sized {
    type Item;
    fn expand(self, s: &Scope, body: &mut dyn FnMut(&Scope, Self::Item));
    fn expand_unroll(self, s: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(s, body)
    }
    fn const_len(&self) -> Option<usize> {
        None
    }
}
pub fn for_expand<I: Iterable>(s: &Scope, range: I, mut body: impl FnMut(&Scope, I::Item)) {
    range.expand(s, &mut body);
}
pub struct RangeExpand<T> {
    start: NativeExpand<T>,
    end: NativeExpand<T>,
    step: NativeExpand<T>,
}
impl<T: ShaderPrimitive> RangeExpand<T> {
    pub fn new(start: NativeExpand<T>, end: NativeExpand<T>) -> Self {
        Self {
            start,
            end,
            step: NativeExpand::integer(1),
        }
    }
}
impl<T: ShaderPrimitive> Iterable for RangeExpand<T> {
    type Item = NativeExpand<T>;
    fn expand(self, s: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        let item = s.local(self.start);
        s.begin_loop();
        s.condition(item.__expand_lt_method(s, self.end));
        let id = match item {
            NativeExpand::Local(id) => id,
            _ => unreachable!(),
        };
        s.invalidate(id);
        let before = s.operations.get();
        body(s, item);
        if let (Some(start), Some(end), Some(step)) = (
            self.start.constant(),
            self.end.constant(),
            self.step.constant(),
        ) {
            let count = (end.bits() - start.bits()).max(0) as usize;
            let more = count
                .div_ceil(step.bits().max(1) as usize)
                .saturating_sub(1);
            s.operations
                .update(|n| n.saturating_add(more.saturating_mul(n - before)));
        }
        s.emit(Instruction::Increment {
            id,
            step: self.step.operand(),
        });
        s.end();
    }
}
pub mod range_stepped {
    use super::*;
    pub fn expand<T: ShaderPrimitive>(
        _: &Scope,
        start: NativeExpand<T>,
        end: NativeExpand<T>,
        step: NativeExpand<T>,
    ) -> RangeExpand<T> {
        RangeExpand { start, end, step }
    }
}
impl<T, const N: usize> Iterable for [T; N] {
    type Item = T;
    fn expand(self, s: &Scope, body: &mut dyn FnMut(&Scope, T)) {
        self.into_iter().for_each(|v| body(s, v));
    }
    fn const_len(&self) -> Option<usize> {
        Some(N)
    }
}
