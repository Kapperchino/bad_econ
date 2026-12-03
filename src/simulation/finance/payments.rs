use super::*;
use crate::simulation::system::Kernel;
use crate::{
    ledger::{Decision, EMPTY, LEG_WORDS, LegLayout, MAX_LEGS, TickLayout},
    simulation::{
        Trace,
        storage::{
            buffers::SchedulerBuffers,
            flags::ControlLayout,
            layout::{EVENT_WORDS, LinkLayout, MIN_BUFFER_WORDS, ScratchLayout},
            rows::{RecordView, word_layout},
        },
    },
};
use bytemuck::Zeroable;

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

#[cube]
impl PaymentLeg {
    fn post(&self, output: &mut [u32], base: usize) {
        output[base + LegLayout::COORDINATE] = self.coordinate;
        output[base + LegLayout::DEBIT_LOW] = self.debit.extract(0usize);
        output[base + LegLayout::DEBIT_HIGH] = self.debit.extract(1usize);
        output[base + LegLayout::CREDIT_LOW] = self.credit.extract(0usize);
        output[base + LegLayout::CREDIT_HIGH] = self.credit.extract(1usize);
    }
}

#[derive(CubeType, CubeLaunch)]
struct PaymentInput {
    input: Box<[u32]>,
    output: Box<[u32]>,
    count: u32,
}

struct BankPaymentConstruction;

#[cube]
impl Kernel for BankPaymentConstruction {
    type Input = PaymentInput;

    fn execute(mut input: PaymentInput) {
        let id = ABSOLUTE_POS as u32;
        if id < input.count {
            let record = RecordView::at(&input.input, id as usize * PaymentRecord::WORDS);
            let event = id as usize * EVENT_WORDS;
            for leg in 0..MAX_LEGS {
                for word in 0..LEG_WORDS {
                    input.output[event + leg * LEG_WORDS + word] =
                        select(word == LegLayout::COORDINATE, EMPTY, 0);
                }
            }
            let payer = record.number(PaymentRecord::PAYER);
            let payee = record.number(PaymentRecord::PAYEE);
            let sender = record.number(PaymentRecord::PAYER_RESERVE);
            let receiver = record.number(PaymentRecord::PAYEE_RESERVE);
            let amount = record.amount(PaymentRecord::AMOUNT);
            PaymentLeg {
                coordinate: payer,
                debit: amount,
                credit: select(payer == payee, amount, zero()),
            }
            .post(&mut input.output, event);
            if payer != payee {
                PaymentLeg {
                    coordinate: payee,
                    debit: zero(),
                    credit: amount,
                }
                .post(&mut input.output, event + LEG_WORDS);
            }
            if sender != receiver {
                PaymentLeg {
                    coordinate: sender,
                    debit: amount,
                    credit: zero(),
                }
                .post(&mut input.output, event + 2 * LEG_WORDS);
                PaymentLeg {
                    coordinate: receiver,
                    debit: zero(),
                    credit: amount,
                }
                .post(&mut input.output, event + 3 * LEG_WORDS);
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
    match distinct_instruments && bounded && ordered {
        true => Ok(()),
        false => Err(anyhow!(
            "bank payments require disjoint deposit/reserve instruments and canonical unique identities"
        )),
    }?;
    let records = payments.iter().map(PaymentRecord::from).collect::<Vec<_>>();
    let input = device.record_tensor(&records);
    let events = device.empty((payments.len() * EVENT_WORDS).max(MIN_BUFFER_WORDS));
    let scratch =
        device.empty((payments.len() * ScratchLayout::WORDS_PER_EVENT).max(MIN_BUFFER_WORDS));
    let links = device.empty((payments.len() * LinkLayout::WORDS_PER_EVENT).max(MIN_BUFFER_WORDS));
    let control = device.tensor(bytemuck::cast_slice(&[ControlLayout::zeroed()]));
    BankPaymentConstruction::launch_elements(
        device,
        payments.len(),
        PaymentInputLaunch {
            input: input.buffer_arg(),
            output: events.buffer_arg(),
            count: payments.len() as u32,
        },
    );
    let result = crate::simulation::execute(
        device,
        SchedulerBuffers {
            state,
            events: &events,
            scratch: &scratch,
            control: &control,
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
