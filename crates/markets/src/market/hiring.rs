use super::{proposals::MarketProposal, search::mark_order, work::MarketWork};
use crate::households::employment::{LaborOffer, seeks_work, team};
use crate::*;
use anyhow::Result;
use bad_econ_compute::{
    gpu::{random::mix, tensor::word_slice},
    system::Tiling,
};
use bad_econ_core::{
    operator::{Fare, Ladder, PriceOrder, Sharing, Supply, TradeRows, Want},
    stream::{RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::labor::UnionStanding;
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
};

const PAY_BITS: u32 = 20;
const HIGHEST_PAY: u32 = (1 << PAY_BITS) - 1;
const PAY_SCALE: u32 = 100;
const TURN_BITS: u32 = 8;
const LOTTERY_BITS: u32 = 16;
const USUAL_SHIFT_MINUTES: u32 = 600;

#[derive(Clone, Copy)]
enum Gate {
    Open,
    Picketed,
}

impl Gate {
    const OPEN: u32 = 1 << Self::Open as u32;
    const EVERY: u32 = Self::OPEN | 1 << Self::Picketed as u32;
}

#[cube]
fn passable(ledger: &Ledger<'_>, worker: u32) -> u32 {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(i64::from(Gate::OPEN))),
        LaborOrganization::Unions => select(
            ledger
                .code::<UnionStanding>(worker)
                .is(UnionStanding::Unorganized),
            comptime!(Gate::EVERY),
            comptime!(Gate::OPEN),
        ),
    }
}

#[cube]
fn gate(ledger: &Ledger<'_>, firm: u32) -> u32 {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => u32::new(comptime!(Gate::Open as i64)),
        LaborOrganization::Unions => select(
            Workplace::at(ledger, firm).struck(),
            comptime!(Gate::Picketed as u32),
            comptime!(Gate::Open as u32),
        ),
    }
}

#[cube]
fn recruits(ledger: &Ledger<'_>, firm: u32) -> bool {
    match comptime!(ledger.config.labor) {
        LaborOrganization::Individual => true,
        LaborOrganization::Unions => !Workplace::at(ledger, firm).idled(),
    }
}

pub fn offer_jobs(
    host: &EconomyHost<'_>,
    market: &MarketWork,
    parameters: &EconomyParameters,
) -> Result<()> {
    let device = host.device();
    let config = host.config();
    let workers = config.first_firm as usize;
    let firms = config.actors as usize - workers;
    let each_worker = || Tiling::whole(ITEMS, workers, device.workgroup());
    let seekers = StreamStore::new::<Want>(device, "seekers", workers, 0);
    host.dispatch::<_, SeekerInput>(list_seekers, each_worker(), |_| SeekerInputLaunch {
        towns: config.towns.towns.buffer_arg(),
        grid: config.towns.grid().launch(),
        flags: seekers.flags().buffer_arg(),
        records: seekers.records().buffer_arg(),
        workers: workers as u32,
        parameters: parameters.launch(),
    });
    let vacancies = StreamStore::new::<Supply>(device, "vacancies", firms, 0);
    host.dispatch::<_, VacancyInput>(
        list_vacancies,
        Tiling::whole(ITEMS, firms, device.workgroup()),
        |_| VacancyInputLaunch {
            towns: config.towns.towns.buffer_arg(),
            grid: config.towns.grid().launch(),
            flags: vacancies.flags().buffer_arg(),
            records: vacancies.records().buffer_arg(),
            firms: firms as u32,
            parameters: parameters.launch(),
        },
    );
    let hired = Ladder {
        levels: &config.towns.nationwide(),
        want_bits: LOTTERY_BITS,
        supply_bits: PAY_BITS + TURN_BITS,
        wants: Sharing::InTurn,
        supplies: Sharing::CheapestFirst,
        prices: PriceOrder::CheapestFirst,
        fare: Fare {
            speed: config.commute_speed,
            reach: config.search_radius,
        },
    }
    .run(device, &seekers, &[&vacancies])?
    .by_claim(device, workers);
    let flags = super::orders::success_regions_offset(config.actors as usize);
    device.clear(&word_slice(
        &market.searches.successes,
        flags,
        config.actors as usize,
    ));
    hired.iter().for_each(|book| {
        host.dispatch::<_, JobInput>(apply_for_jobs, each_worker(), |_| JobInputLaunch {
            workers: workers as u32,
            trades: book.trades.records().buffer_arg(),
            trade_count: book.trades.capacity as u32,
            proposals: market.work.proposals.buffer_arg(),
            successes: market.searches.successes.buffer_arg(),
            parameters: parameters.launch(),
        });
    });
    Ok(())
}

#[derive(CubeType, CubeLaunch)]
struct SeekerInput {
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    workers: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::opening_minutes,
    Actor::premises_rent,
    Actor::baking_remainder,
    Actor::basic_output_ticks,
    Actor::business_opening_cash,
    Actor::cash,
    Actor::eligible_workers,
    Actor::employed,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::equipment_condition,
    Actor::food_need,
    Actor::food_price,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::gross_income,
    Actor::home_time,
    Actor::inventory,
    Actor::job,
    Actor::job_days_remaining,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::plan,
    Actor::price,
    Actor::rent_arrears,
    Actor::replacement_cost,
    Actor::retail_open,
    Actor::safety_provision,
    Actor::sales,
    Actor::slots,
    Actor::stock_coverage,
    Actor::time,
    Actor::union_standing,
    Actor::wage,
    Firm::brokerage,
    Firm::retail_cost,
    Firm::retail_demand,
    Firm::retail_quote
))]
fn list_seekers(
    mut books: Books,
    mut control: Control,
    mut input: Config<SeekerInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let worker = members.item;
    if worker < input.value.workers {
        let economy = EconomyView::of(&books);
        let seeking = seeks_work(
            &economy,
            &mut control.words,
            &input.value.parameters,
            worker,
        );
        input.value.flags.set(worker, u32::cast_from(seeking));
        if seeking {
            let x = books.actors.x(worker);
            let y = books.actors.y(worker);
            Want::store(
                &mut input.value.records,
                input.value.workers,
                worker,
                Want {
                    owner: worker,
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: mix(worker ^ mix(input.value.parameters.settlement_rotation))
                        >> comptime!(u32::BITS - LOTTERY_BITS),
                    access: passable(&economy.ledger, worker),
                    limit: comptime!(u32::MAX / 2),
                    rate: max(
                        books.config.starting_wage
                            * comptime!(PAY_SCALE * crate::policy::COMMUTE_LEGS)
                            / comptime!(USUAL_SHIFT_MINUTES),
                        1,
                    ),
                    x,
                    y,
                    amount: ticks(team(&economy.ledger, worker), 0),
                    budget: ticks(0u32, comptime!(u32::MAX / 2)),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct VacancyInput {
    towns: Words,
    grid: SpatialGrid,
    flags: Words,
    records: Words,
    firms: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::dispute,
    Actor::employer_tactic,
    Actor::equipment_condition,
    Actor::safety_provision,
    Actor::slots,
    Actor::wage
))]
fn list_vacancies(mut books: Books, mut input: Config<VacancyInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.firms {
        let config = &books.config;
        let firm = config.first_firm + row;
        let ledger = EconomyView::of(&books).ledger;
        let slots = ledger.number(Field::Slots, firm);
        let hiring = slots > 0 && recruits(&ledger, firm);
        input.value.flags.set(row, u32::cast_from(hiring));
        if hiring {
            let mut pay = ledger.number(Field::Wage, firm) * comptime!(PAY_SCALE);
            if comptime!(config.home_production == HomeProduction::Available) {
                let conditions = 500
                    + ledger.number(Field::EquipmentCondition, firm) / 2
                    + ledger.number(Field::SafetyProvision, firm) / 4;
                pay = pay * conditions / 1000;
            }
            let asked = comptime!(HIGHEST_PAY) - min(pay, comptime!(HIGHEST_PAY));
            let x = books.actors.x(firm);
            let y = books.actors.y(firm);
            Supply::store(
                &mut input.value.records,
                input.value.firms,
                row,
                Supply {
                    owner: row,
                    kind: gate(&ledger, firm),
                    home: input.value.towns.get(input.value.grid.cell_at(x, y)),
                    node: 0u32,
                    rank: asked << comptime!(TURN_BITS)
                        | mix(firm ^ mix(input.value.parameters.settlement_rotation))
                            >> comptime!(u32::BITS - TURN_BITS),
                    price: asked,
                    x,
                    y,
                    amount: ticks(slots, 0),
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct JobInput {
    workers: u32,
    trades: Words,
    trade_count: u32,
    proposals: Words,
    successes: Box<[u32]>,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::baking_remainder,
    Actor::basic_output_ticks,
    Actor::cash,
    Actor::eligible_workers,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::equipment_condition,
    Actor::food_need,
    Actor::food_price,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::gross_income,
    Actor::home_time,
    Actor::inventory,
    Actor::job,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::living_members,
    Actor::opening_minutes,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Actor::retail_open,
    Actor::safety_provision,
    Actor::sales,
    Actor::slots,
    Actor::stock_coverage,
    Actor::time,
    Actor::wage,
    Firm::brokerage,
    Firm::retail_cost,
    Firm::retail_demand,
    Firm::retail_quote
))]
fn apply_for_jobs(
    mut books: Books,
    mut control: Control,
    mut input: Config<JobInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let worker = members.item;
    if worker == 0 {
        control.words[flags::SEARCHES_WORD] = input.value.workers;
    }
    if worker < input.value.workers {
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let row = trades.first(worker);
        let mut application = MarketProposal::none();
        if trades.holds(row, worker) {
            let economy = EconomyView::of(&books);
            let newcomer = books.config.first_firm + trades.trade(row).offer;
            let employer = economy.ledger.number(Field::Job, worker);
            let firm = if employer > 0 && economy.ledger.number(Field::Slots, employer - 1) > 0 {
                preferred(&economy, &mut control.words, worker, employer - 1, newcomer)
            } else {
                newcomer
            };
            let offer = LaborOffer::new(&economy, &mut control.words, worker, firm);
            if offer.eligible {
                application.peer = firm;
                application.quantity = offer.quantity;
                application.trip = offer.trip;
            }
        }
        application.store(&mut input.value.proposals, worker);
        mark_order(
            books.config.actors,
            &mut input.value.successes,
            &input.value.parameters,
            worker,
            u32::cast_from(application.peer != NO_ACTOR),
        );
    }
}

#[cube]
fn preferred(
    economy: &EconomyView<'_>,
    control: &mut [u32],
    worker: u32,
    employer: u32,
    newcomer: u32,
) -> u32 {
    let current = LaborOffer::new(economy, control, worker, employer);
    let rival = LaborOffer::new(economy, control, worker, newcomer);
    let stays = current.eligible && !(rival.eligible && lt(current.score, rival.score));
    select(stays, employer, newcomer)
}
