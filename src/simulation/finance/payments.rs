use super::*;
use crate::simulation::system::{Kernel, Partitioning, Tiling};
use crate::{
    ledger::{Decision, EMPTY, LEG_WORDS, LegLayout, TickLayout},
    simulation::{
        Trace,
        gpu::control::ControlBuffer,
        storage::{
            buffers::SchedulerBuffers,
            layout::{EVENT_WORDS, LinkLayout, MIN_BUFFER_WORDS, ScratchLayout},
            rows::word_layout,
            tiles::{Row, coordinates},
        },
    },
};
use cubecl::tile::{Dimension, Tile, TileTensor};

const PAYMENT: Dimension = Dimension(2);
const PAYMENT_WORD: Dimension = Dimension(3);
const EVENT_WORD: Dimension = Dimension(4);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankAccount {
    pub deposit: Coordinate,
    pub reserve: Coordinate,
}

#[derive(Clone, Copy, Debug)]
pub struct BankPayment {
    pub identity: u64,
    pub payer: BankAccount,
    pub payee: BankAccount,
    pub amount: u64,
}

word_layout!(pub(super) struct PaymentRecord {
    payer: u32 => PAYER,
    payee: u32 => PAYEE,
    payer_reserve: u32 => PAYER_RESERVE,
    payee_reserve: u32 => PAYEE_RESERVE,
    amount: TickLayout => AMOUNT,
});

impl From<&BankPayment> for PaymentRecord {
    fn from(payment: &BankPayment) -> Self {
        Self {
            payer: payment.payer.deposit.0,
            payee: payment.payee.deposit.0,
            payer_reserve: payment.payer.reserve.0,
            payee_reserve: payment.payee.reserve.0,
            amount: payment.amount.into(),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
struct PaymentLeg {
    coordinate: u32,
    debit: Ticks,
    credit: Ticks,
}

#[derive(CubeType)]
struct EventRow {
    window: Tile,
}

#[cube]
impl EventRow {
    fn of(window: Tile) -> EventRow {
        EventRow { window }
    }

    fn set(&mut self, word: u32, value: u32) {
        let mut view = self.window.view_mut::<u32, Const<1>>();
        view.write(
            coordinates(0u32, word),
            Vector::<u32, Const<1>>::cast_from(value),
        );
    }

    fn post(&mut self, leg: u32, posted: &PaymentLeg) {
        let base = leg * LEG_WORDS as u32;
        self.set(base + LegLayout::COORDINATE as u32, posted.coordinate);
        self.set(
            base + LegLayout::DEBIT_LOW as u32,
            posted.debit.extract(0usize),
        );
        self.set(
            base + LegLayout::DEBIT_HIGH as u32,
            posted.debit.extract(1usize),
        );
        self.set(
            base + LegLayout::CREDIT_LOW as u32,
            posted.credit.extract(0usize),
        );
        self.set(
            base + LegLayout::CREDIT_HIGH as u32,
            posted.credit.extract(1usize),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct PaymentTiles {
    payments: TileTensor<'static>,
    events: TileTensor<'static>,
    count: u32,
}

struct BankPaymentConstruction;

#[cube]
impl Kernel for BankPaymentConstruction {
    type Input = PaymentTiles;

    fn execute(mut input: PaymentTiles, space: &Partitioning) {
        let payments = input.payments.tile(space);
        let events = input.events.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(PAYMENT) as u32) < input.count {
                    let record = Row::of(&payments.at(&unit), PAYMENT_WORD);
                    let mut event = EventRow::of(events.at(&unit));
                    for word in 0..EVENT_WORDS as u32 {
                        event.set(
                            word,
                            select(
                                word % LEG_WORDS as u32 == LegLayout::COORDINATE as u32,
                                EMPTY,
                                0,
                            ),
                        );
                    }
                    let payer = record.number(PaymentRecord::PAYER);
                    let payee = record.number(PaymentRecord::PAYEE);
                    let sender = record.number(PaymentRecord::PAYER_RESERVE);
                    let receiver = record.number(PaymentRecord::PAYEE_RESERVE);
                    let amount = record.amount(PaymentRecord::AMOUNT);
                    event.post(
                        0u32,
                        &PaymentLeg {
                            coordinate: payer,
                            debit: amount,
                            credit: select(payer == payee, amount, zero()),
                        },
                    );
                    if payer != payee {
                        event.post(
                            1u32,
                            &PaymentLeg {
                                coordinate: payee,
                                debit: zero(),
                                credit: amount,
                            },
                        );
                    }
                    if sender != receiver {
                        event.post(
                            2u32,
                            &PaymentLeg {
                                coordinate: sender,
                                debit: amount,
                                credit: zero(),
                            },
                        );
                        event.post(
                            3u32,
                            &PaymentLeg {
                                coordinate: receiver,
                                debit: zero(),
                                credit: amount,
                            },
                        );
                    }
                }
            }
        }
    }
}

pub fn bank_payments(
    device: &Device,
    balances: &[u64],
    payments: &[BankPayment],
) -> Result<crate::simulation::LedgerResult> {
    let state = device.tensor(bytemuck::cast_slice(&crate::simulation::encode(balances)));
    let decisions = post_bank_payments(device, &state, payments)?;
    Ok(crate::simulation::LedgerResult {
        state: crate::simulation::decode(&device.read(&state)?),
        decisions: decisions.decisions,
        frontier_depth: decisions.frontier_depth,
    })
}

pub struct BankPaymentResult {
    pub decisions: Vec<Decision>,
    pub frontier_depth: usize,
}

pub fn post_bank_payments(
    device: &Device,
    state: &CubeTensor,
    payments: &[BankPayment],
) -> Result<BankPaymentResult> {
    let accounts = payments
        .iter()
        .flat_map(|payment| [payment.payer, payment.payee])
        .try_fold(BTreeMap::new(), |mut accounts, account| {
            match accounts.insert(account.deposit, account.reserve) {
                Some(prior) if prior != account.reserve => {
                    Err(anyhow!("deposit account belongs to conflicting banks"))
                }
                _ => Ok(accounts),
            }
        })?;
    let distinct_instruments = accounts
        .values()
        .all(|reserve| !accounts.contains_key(reserve));
    let bounded = accounts.iter().all(|(deposit, reserve)| {
        [deposit, reserve]
            .into_iter()
            .all(|coordinate| (coordinate.0 as usize) < state.meta.shape()[0] / TICK_WORDS)
    });
    let ordered = payments
        .windows(2)
        .all(|pair| pair[0].identity < pair[1].identity)
        && payments.iter().all(|payment| payment.identity > 0);
    (distinct_instruments && bounded && ordered)
        .then_some(())
        .context(
            "bank payments require disjoint deposit/reserve instruments and canonical unique identities",
        )?;
    let records = payments.iter().map(PaymentRecord::from).collect::<Vec<_>>();
    let input = device.record_tensor(&records);
    let events = device.empty((payments.len() * EVENT_WORDS).max(MIN_BUFFER_WORDS));
    let scratch =
        device.empty((payments.len() * ScratchLayout::WORDS_PER_EVENT).max(MIN_BUFFER_WORDS));
    let links = device.empty((payments.len() * LinkLayout::WORDS_PER_EVENT).max(MIN_BUFFER_WORDS));
    let control = ControlBuffer::new(device);
    BankPaymentConstruction::launch_tiled(
        device,
        Tiling::over(PAYMENT, payments.len(), device.workgroup)
            .axis(PAYMENT_WORD, PaymentRecord::WORDS)
            .axis(EVENT_WORD, EVENT_WORDS),
        |binder| PaymentTilesLaunch {
            payments: binder.bind(
                &input,
                &[PAYMENT, PAYMENT_WORD],
                &[payments.len(), PaymentRecord::WORDS],
            ),
            events: binder.bind(
                &events,
                &[PAYMENT, EVENT_WORD],
                &[payments.len(), EVENT_WORDS],
            ),
            count: payments.len() as u32,
        },
    );
    let result = crate::simulation::execute(
        device,
        SchedulerBuffers {
            state,
            events: &events,
            scratch: &scratch,
            control: control.tensor(),
            links: &links,
        },
        payments.len(),
        Trace::Record,
    )?;
    Ok(BankPaymentResult {
        decisions: result.decisions,
        frontier_depth: result.depth,
    })
}
