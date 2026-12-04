use super::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum SkipBound {
    End,
    Limit,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation::economy) enum CursorWrap {
    Modulo,
    UnitStrideSubtract,
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct CellScan {
    pub begin: u32,
    pub end: u32,
    pub limit: u32,
    pub length: u32,
    pub stride: u32,
}

#[cube]
impl CellScan {
    pub(in crate::simulation::economy) fn rotated(&self, cursor: u32) -> u32 {
        self.begin + cursor
    }

    pub(in crate::simulation::economy) fn strided(&self, cursor: u32, offset: u32) -> u32 {
        self.begin + (cursor + offset * self.stride) % max(self.length, 1)
    }

    pub(in crate::simulation::economy) fn block_tail(
        &self,
        rotated: u32,
        block: u32,
        position: u32,
        #[comptime] size: u32,
        #[comptime] bound: SkipBound,
    ) -> u32 {
        let last = match comptime!(bound) {
            SkipBound::End => self.end,
            SkipBound::Limit => self.limit,
        };
        min(min((block + 1) * size, self.end) - rotated, last - position)
    }

    pub(in crate::simulation::economy) fn advance(
        &self,
        cursor: &mut u32,
        moved: u32,
        #[comptime] wrap: CursorWrap,
    ) {
        match comptime!(wrap) {
            CursorWrap::Modulo => {
                *cursor = (*cursor + moved * self.stride) % max(self.length, 1);
            }
            CursorWrap::UnitStrideSubtract => {
                let next = *cursor + moved * self.stride;
                if self.stride == 1 {
                    *cursor = select(next < self.length, next, next - self.length);
                } else {
                    *cursor = next % max(self.length, 1);
                }
            }
        }
    }
}
