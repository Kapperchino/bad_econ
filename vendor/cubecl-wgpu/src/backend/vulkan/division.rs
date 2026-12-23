use alloc::vec::Vec;
use rspirv::{
    dr::{Builder, Error, Instruction, Module, Operand},
    spirv::{FunctionControl, GLOp, Op, Word},
};

const PROPRIETARY_NVIDIA_DRIVER: &str = "NVIDIA";
const CORRECTIONS: usize = 2;

type Emitted = Result<Word, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LongDivision {
    Native,
    Emulated,
}

impl LongDivision {
    pub(super) fn of(adapter: &wgpu::AdapterInfo) -> Self {
        match adapter.driver.as_str() {
            PROPRIETARY_NVIDIA_DRIVER => Self::Emulated,
            _ => Self::Native,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(super) enum DivisionError {
    #[error("signed and vector 64-bit divisions have no emulation")]
    Unsupported,
    #[error("could not emit the 64-bit division: {0}")]
    Emission(#[from] Error),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Division {
    Quotient,
    Remainder,
    Unsupported,
}

struct LongTypes {
    scalars: Vec<Word>,
    vectors: Vec<Word>,
}

impl LongTypes {
    fn of(module: &Module) -> Self {
        let declared = |opcode: Op, accepts: &dyn Fn(&Operand) -> bool| {
            module
                .types_global_values
                .iter()
                .filter(|global| {
                    global.class.opcode == opcode && global.operands.first().is_some_and(accepts)
                })
                .filter_map(|global| global.result_id)
                .collect::<Vec<_>>()
        };
        let scalars = declared(Op::TypeInt, &|width| *width == Operand::LiteralBit32(64));
        let vectors = declared(
            Op::TypeVector,
            &|element| matches!(element, Operand::IdRef(id) if scalars.contains(id)),
        );
        Self { scalars, vectors }
    }

    fn division(&self, instruction: &Instruction) -> Option<Division> {
        let produced = instruction.result_type?;
        match (
            instruction.class.opcode,
            self.scalars.contains(&produced),
            self.vectors.contains(&produced),
        ) {
            (Op::UDiv, true, _) => Some(Division::Quotient),
            (Op::UMod, true, _) => Some(Division::Remainder),
            (Op::SDiv | Op::SRem | Op::SMod, true, _)
            | (Op::UDiv | Op::UMod | Op::SDiv | Op::SRem | Op::SMod, _, true) => {
                Some(Division::Unsupported)
            }
            _ => None,
        }
    }

    fn divisions(&self, module: &Module) -> Vec<Division> {
        module
            .all_inst_iter()
            .filter_map(|instruction| self.division(instruction))
            .collect()
    }
}

struct Emulation {
    quotient: Word,
    remainder: Word,
}

impl Emulation {
    fn emit(builder: &mut Builder) -> Result<Self, Error> {
        let mut emitter = Emitter::new(builder);
        let digit = emitter.digit()?;
        let narrow = emitter.narrow(digit)?;
        let quotient = emitter.quotient(narrow)?;
        let remainder = emitter.remainder(quotient)?;
        Ok(Self {
            quotient,
            remainder,
        })
    }

    fn replace(&self, types: &LongTypes, instruction: &mut Instruction) {
        let function = match types.division(instruction) {
            Some(Division::Quotient) => Some(self.quotient),
            Some(Division::Remainder) => Some(self.remainder),
            Some(Division::Unsupported) | None => None,
        };
        if let Some(function) = function {
            let operands = core::iter::once(Operand::IdRef(function))
                .chain(instruction.operands.drain(..))
                .collect();
            *instruction = Instruction::new(
                Op::FunctionCall,
                instruction.result_type,
                instruction.result_id,
                operands,
            );
        }
    }
}

pub(super) fn emulate_long_division(module: Module) -> Result<Module, DivisionError> {
    let types = LongTypes::of(&module);
    let divisions = types.divisions(&module);
    match (
        divisions.is_empty(),
        divisions.contains(&Division::Unsupported),
    ) {
        (true, _) => Ok(module),
        (false, true) => Err(DivisionError::Unsupported),
        (false, false) => {
            let mut builder = Builder::new_from_module(module);
            let emulation = Emulation::emit(&mut builder)?;
            let mut module = builder.module();
            module
                .functions
                .iter_mut()
                .flat_map(|function| &mut function.blocks)
                .flat_map(|block| &mut block.instructions)
                .for_each(|instruction| emulation.replace(&types, instruction));
            Ok(module)
        }
    }
}

struct Emitter<'b> {
    builder: &'b mut Builder,
    math: Word,
    truth: Word,
    word: Word,
    long: Word,
}

impl<'b> Emitter<'b> {
    fn new(builder: &'b mut Builder) -> Self {
        Self {
            math: builder.ext_inst_import("GLSL.std.450"),
            truth: builder.type_bool(),
            word: builder.type_int(32, 0),
            long: builder.type_int(64, 0),
            builder,
        }
    }

    fn function<const N: usize>(
        &mut self,
        returned: Word,
        taken: [Word; N],
        body: impl FnOnce(&mut Self, [Word; N]) -> Emitted,
    ) -> Emitted {
        let signature = self.builder.type_function(returned, taken);
        let function =
            self.builder
                .begin_function(returned, None, FunctionControl::NONE, signature)?;
        let mut parameters = taken;
        parameters.iter_mut().try_for_each(|parameter| {
            *parameter = self.builder.function_parameter(*parameter)?;
            Ok::<_, Error>(())
        })?;
        self.builder.begin_block(None)?;
        let value = body(self, parameters)?;
        self.builder.ret_value(value)?;
        self.builder.end_function()?;
        Ok(function)
    }

    fn word(&mut self, value: u32) -> Word {
        self.builder.constant_bit32(self.word, value)
    }

    fn long(&mut self, value: u64) -> Word {
        self.builder.constant_bit64(self.long, value)
    }

    fn widen(&mut self, word: Word) -> Emitted {
        self.builder.u_convert(self.long, None, word)
    }

    fn low(&mut self, long: Word) -> Emitted {
        self.builder.u_convert(self.word, None, long)
    }

    fn high(&mut self, long: Word) -> Emitted {
        let bits = self.word(32);
        let shifted = self.shift_right(long, bits)?;
        self.low(shifted)
    }

    fn joined(&mut self, high: Word, low: Word) -> Emitted {
        let bits = self.word(32);
        let high = self.widen(high)?;
        let high = self.shift_left(high, bits)?;
        let low = self.widen(low)?;
        self.builder.bitwise_or(self.long, None, high, low)
    }

    fn shift_left(&mut self, long: Word, bits: Word) -> Emitted {
        self.builder.shift_left_logical(self.long, None, long, bits)
    }

    fn shift_right(&mut self, long: Word, bits: Word) -> Emitted {
        self.builder
            .shift_right_logical(self.long, None, long, bits)
    }

    fn less_product(&mut self, long: Word, left: Word, right: Word) -> Emitted {
        let product = self.builder.i_mul(self.long, None, left, right)?;
        self.builder.i_sub(self.long, None, long, product)
    }

    fn leading_zeros(&mut self, word: Word) -> Emitted {
        let highest = self.builder.ext_inst(
            self.word,
            None,
            self.math,
            GLOp::FindUMsb as Word,
            [Operand::IdRef(word)],
        )?;
        let top = self.word(31);
        self.builder.i_sub(self.word, None, top, highest)
    }

    fn digit(&mut self) -> Emitted {
        self.function(
            self.word,
            [self.long, self.word],
            |emitter, [head, divisor]| {
                let half = emitter.word(16);
                let largest = emitter.word(0xffff);
                let one = emitter.word(1);
                let zero = emitter.word(0);
                let leading = emitter.shift_right(head, half)?;
                let leading = emitter.low(leading)?;
                let builder = &mut *emitter.builder;
                let coarse = builder.shift_right_logical(emitter.word, None, divisor, half)?;
                let estimate = builder.u_div(emitter.word, None, leading, coarse)?;
                let fits = builder.u_less_than(emitter.truth, None, estimate, largest)?;
                let estimate = builder.select(emitter.word, None, fits, estimate, largest)?;
                let divisor = emitter.widen(divisor)?;
                (0..CORRECTIONS).try_fold(estimate, |estimate, _| {
                    let wide = emitter.widen(estimate)?;
                    let builder = &mut *emitter.builder;
                    let product = builder.i_mul(emitter.long, None, wide, divisor)?;
                    let over = builder.u_greater_than(emitter.truth, None, product, head)?;
                    let excess = builder.select(emitter.word, None, over, one, zero)?;
                    builder.i_sub(emitter.word, None, estimate, excess)
                })
            },
        )
    }

    fn narrow(&mut self, digit: Word) -> Emitted {
        self.function(
            self.word,
            [self.long, self.word],
            |emitter, [value, divisor]| {
                let half = emitter.word(16);
                let mask = emitter.long(0xffff);
                let shift = emitter.leading_zeros(divisor)?;
                let divisor =
                    emitter
                        .builder
                        .shift_left_logical(emitter.word, None, divisor, shift)?;
                let value = emitter.shift_left(value, shift)?;
                let head = emitter.shift_right(value, half)?;
                let first =
                    emitter
                        .builder
                        .function_call(emitter.word, None, digit, [head, divisor])?;
                let wide_first = emitter.widen(first)?;
                let wide_divisor = emitter.widen(divisor)?;
                let rest = emitter.less_product(head, wide_first, wide_divisor)?;
                let rest = emitter.shift_left(rest, half)?;
                let builder = &mut *emitter.builder;
                let tail = builder.bitwise_and(emitter.long, None, value, mask)?;
                let head = builder.bitwise_or(emitter.long, None, rest, tail)?;
                let second = builder.function_call(emitter.word, None, digit, [head, divisor])?;
                let first = builder.shift_left_logical(emitter.word, None, first, half)?;
                builder.bitwise_or(emitter.word, None, first, second)
            },
        )
    }

    fn quotient(&mut self, narrow: Word) -> Emitted {
        self.function(self.long, [self.long; 2], |emitter, [value, divisor]| {
            let zero = emitter.word(0);
            let one = emitter.word(1);
            let long_zero = emitter.long(0);
            let long_one = emitter.long(1);
            let spare = emitter.word(31);

            let value_high = emitter.high(value)?;
            let value_low = emitter.low(value)?;
            let divisor_high = emitter.high(divisor)?;
            let divisor_low = emitter.low(divisor)?;
            let wide = emitter
                .builder
                .i_not_equal(emitter.truth, None, divisor_high, zero)?;

            let builder = &mut *emitter.builder;
            let absent = builder.i_equal(emitter.truth, None, divisor_low, zero)?;
            let short = builder.select(emitter.word, None, absent, one, divisor_low)?;
            let upper = builder.u_div(emitter.word, None, value_high, short)?;
            let taken = builder.i_mul(emitter.word, None, upper, short)?;
            let rest = builder.i_sub(emitter.word, None, value_high, taken)?;
            let short_value = emitter.joined(rest, value_low)?;

            let shift = emitter.leading_zeros(divisor_high)?;
            let scaled = emitter.shift_left(divisor, shift)?;
            let scaled = emitter.high(scaled)?;
            let halved = emitter.shift_right(value, one)?;

            let builder = &mut *emitter.builder;
            let narrowed = builder.select(emitter.long, None, wide, halved, short_value)?;
            let by = builder.select(emitter.word, None, wide, scaled, short)?;
            let lower = builder.function_call(emitter.word, None, narrow, [narrowed, by])?;
            let short_quotient = emitter.joined(upper, lower)?;

            let estimate = emitter.widen(lower)?;
            let estimate = emitter.shift_left(estimate, shift)?;
            let estimate = emitter.shift_right(estimate, spare)?;
            let builder = &mut *emitter.builder;
            let some = builder.i_not_equal(emitter.truth, None, estimate, long_zero)?;
            let margin = builder.select(emitter.long, None, some, long_one, long_zero)?;
            let estimate = builder.i_sub(emitter.long, None, estimate, margin)?;
            let rest = emitter.less_product(value, estimate, divisor)?;
            let builder = &mut *emitter.builder;
            let under = builder.u_greater_than_equal(emitter.truth, None, rest, divisor)?;
            let missing = builder.select(emitter.long, None, under, long_one, long_zero)?;
            let wide_quotient = builder.i_add(emitter.long, None, estimate, missing)?;
            builder.select(emitter.long, None, wide, wide_quotient, short_quotient)
        })
    }

    fn remainder(&mut self, quotient: Word) -> Emitted {
        self.function(self.long, [self.long; 2], |emitter, [value, divisor]| {
            let whole =
                emitter
                    .builder
                    .function_call(emitter.long, None, quotient, [value, divisor])?;
            emitter.less_product(value, whole, divisor)
        })
    }
}
