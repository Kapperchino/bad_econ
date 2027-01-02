use naga::{
    AtomicFunction, Barrier, BinaryOperator, CollectiveOperation, Literal, MathFunction, Scalar,
    SubgroupOperation, UnaryOperator,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelElement {
    Scalar(Scalar),
    Pair,
    Atomic,
}

#[derive(Clone, Copy, Debug)]
pub enum KernelValue {
    Literal(Literal),
    Pair([u32; 2]),
    Id(usize),
}

#[derive(Clone, Copy)]
pub enum KernelBuiltin {
    GridSize,
    GroupIndex,
    Unit,
    Lane,
    PlaneWidth,
    PlaneIndex,
}

#[derive(Clone, Copy)]
pub(super) enum Parameter {
    Window(usize),
    Word(usize),
    Decimal(usize),
}

#[derive(Clone, Copy)]
pub(super) enum Base {
    Storage { binding: usize, start: KernelValue },
    Array(usize),
}

#[derive(Clone, Copy)]
pub(super) struct Address {
    pub base: Base,
    pub index: KernelValue,
}

#[derive(Clone, Copy)]
pub(super) enum AtomicOp {
    Fetch(AtomicFunction),
    Compare(KernelValue),
}

#[derive(Clone, Copy)]
pub(super) enum PlaneOp {
    Collective(SubgroupOperation, CollectiveOperation),
    Shuffle(KernelValue),
    ShuffleXor(KernelValue),
}

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Read(KernelValue),
    Builtin(KernelBuiltin),
    Parameter(Parameter),
    Unary(UnaryOperator, KernelValue),
    Binary(BinaryOperator, KernelValue, KernelValue),
    Math(
        MathFunction,
        KernelValue,
        Option<KernelValue>,
        Option<KernelValue>,
    ),
    Select {
        condition: KernelValue,
        yes: KernelValue,
        no: KernelValue,
    },
    Cast(KernelValue, Scalar),
    Bitcast(KernelValue, Scalar),
    Pair(KernelValue, KernelValue),
    Extract(KernelValue, KernelValue),
    Load(Address),
    Atomic(AtomicOp, Address, KernelValue),
    Plane(PlaneOp, KernelElement, KernelValue),
}

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    Define {
        id: usize,
        op: Operation,
    },
    Bind {
        id: usize,
        ty: KernelElement,
        initial: KernelValue,
    },
    Assign {
        id: usize,
        value: KernelValue,
    },
    Increment {
        id: usize,
        step: KernelValue,
    },
    Private {
        id: usize,
        ty: KernelElement,
        count: usize,
    },
    Copy {
        id: usize,
        source: usize,
    },
    Store {
        address: Address,
        value: KernelValue,
        limit: Option<KernelValue>,
    },
    If(KernelValue),
    Else,
    Loop,
    Condition(KernelValue),
    End,
    Barrier(Barrier),
}

impl Address {
    fn cost(self) -> usize {
        match self.base {
            Base::Storage { .. } => 2,
            Base::Array(_) => 1,
        }
    }
}

impl Operation {
    fn cost(self) -> usize {
        match self {
            Self::Builtin(KernelBuiltin::GridSize) | Self::Parameter(Parameter::Decimal(_)) => 3,
            Self::Binary(BinaryOperator::LessEqual | BinaryOperator::GreaterEqual, ..) => 1,
            Self::Binary(..)
            | Self::Parameter(Parameter::Word(_))
            | Self::Builtin(KernelBuiltin::PlaneIndex) => 2,
            Self::Load(address) | Self::Atomic(_, address, _) => address.cost(),
            _ => 1,
        }
    }
}

impl Instruction {
    pub fn cost(self) -> usize {
        match self {
            Self::Define { op, .. } => op.cost(),
            Self::Store { address, limit, .. } => address.cost() + usize::from(limit.is_some()),
            Self::Else => 2,
            _ => 1,
        }
    }
}
