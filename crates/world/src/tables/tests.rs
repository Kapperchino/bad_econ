use super::*;
use crate::{
    configuration::Configured,
    world::{Opening, World},
};
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_core::{
    system,
    table::{At, TableLayout},
    world::{TableStore, Version},
};
use bad_econ_domain::{
    CommercialAccount, Economy, Experiment, Field, GoodAccount, GroupTarget, LayoutColumn,
    RetailHistory, Scenario, ScenarioConfig, StateColumn, StateValues, TRANSIT_FIELDS,
    enterprise::CommercialNetworks,
};

const ACCOUNTS: [(GoodAccount, ColumnId); 5] = [
    (GoodAccount::Inventory, actor::inventory::ID),
    (GoodAccount::Used, actor::goods_used::ID),
    (GoodAccount::Transit, actor::goods_transit::ID),
    (GoodAccount::Consumption, actor::goods_consumed::ID),
    (GoodAccount::HouseholdOutput, actor::household_output::ID),
];

const RETAIL: [(RetailAccount, ColumnId); 9] = [
    (RetailAccount::Quote, firm::retail_quote::ID),
    (RetailAccount::Cost, firm::retail_cost::ID),
    (RetailAccount::Demand, firm::retail_demand::ID),
    (RetailAccount::Orders, firm::retail_orders::ID),
    (RetailAccount::Sold, firm::retail_sold::ID),
    (RetailAccount::SoldFinal, actor::retail_sold_final::ID),
    (RetailAccount::Rival, firm::retail_rival::ID),
    (RetailAccount::Position, firm::retail_position::ID),
    (RetailAccount::Earmarked, firm::retail_earmarked::ID),
];

fn actor_layout(layout: StateLayout) -> TableLayout {
    Actor::schema().logical(&extents(layout))
}

fn firm_layout(layout: StateLayout) -> TableLayout {
    Firm::schema().layout(&extents(layout))
}

const FIELDS: [Field; 229] = [
    Field::Cash,
    Field::Grain,
    Field::Flour,
    Field::Bread,
    Field::Iron,
    Field::Coal,
    Field::Steel,
    Field::Flax,
    Field::Linen,
    Field::Cloth,
    Field::Clothes,
    Field::Wood,
    Field::Tools,
    Field::Furniture,
    Field::Cotton,
    Field::Dye,
    Field::Glass,
    Field::Construction,
    Field::Housing,
    Field::Locomotives,
    Field::Railway,
    Field::LuxuryClothes,
    Field::LuxuryFurniture,
    Field::Fodder,
    Field::Escrow,
    Field::Slots,
    Field::Wage,
    Field::Price,
    Field::Demand,
    Field::Pipeline,
    Field::Time,
    Field::Fatigue,
    Field::Employer,
    Field::Due,
    Field::Employed,
    Field::Transit,
    Field::Sales,
    Field::Unfilled,
    Field::Produced,
    Field::Used,
    Field::Consumed,
    Field::Shortage,
    Field::Plan,
    Field::Purchased,
    Field::Hours,
    Field::GrossIncome,
    Field::PayrollReserve,
    Field::TaxTreasury,
    Field::ChargeTreasury,
    Field::ResearchMinutes,
    Field::LaborMinutes,
    Field::FirstInputTicks,
    Field::SecondInputTicks,
    Field::OutputTicks,
    Field::FirstInput,
    Field::SecondInput,
    Field::BatchCrew,
    Field::ActiveMethod,
    Field::BatchWork,
    Field::FoodNeed,
    Field::FoodFraction,
    Field::LivingMembers,
    Field::Worker,
    Field::EquipmentCondition,
    Field::SafetyProvision,
    Field::HomeMinutes,
    Field::LandPlots,
    Field::CropWork,
    Field::HarvestYear,
    Field::EnterpriseStatus,
    Field::InvestmentGood,
    Field::InvestmentFirm,
    Field::ConstructionRemaining,
    Field::IdleDays,
    Field::InstalledCapital,
    Field::PlantMethod,
    Field::InstalledTools,
    Field::EnterpriseModel,
    Field::StockCoverage,
    Field::RetailMargin,
    Field::ReplacementCost,
    Field::RetailOpen,
    Field::SplitPerson,
    Field::MoveTarget,
    Field::MoveDue,
    Field::MoveX,
    Field::MoveY,
    Field::ParentHousehold,
    Field::EstateSettled,
    Field::BasicLaborMinutes,
    Field::BasicFirstInputTicks,
    Field::BasicSecondInputTicks,
    Field::BasicOutputTicks,
    Field::BasicFirstInput,
    Field::BasicSecondInput,
    Field::BasicBatchCrew,
    Field::FoodAccess,
    Field::HomeTime,
    Field::FirstInputCost,
    Field::SecondInputCost,
    Field::OperatingReserve,
    Field::HouseholdBudget,
    Field::EquityInvested,
    Field::PreviousX,
    Field::PreviousY,
    Field::PendingCapacity,
    Field::Job,
    Field::RentTreasury,
    Field::RentArrears,
    Field::PropertyRegion,
    Field::PropertyUse,
    Field::OccupiedPlots,
    Field::RequestedPlots,
    Field::RequestedWork,
    Field::ReservedPlots,
    Field::DisplacedPlots,
    Field::ProjectStatus,
    Field::HousingStatus,
    Field::RentOverdueDays,
    Field::WorkersPerPlot,
    Field::UnscaledProduced,
    Field::ScaleRemainder,
    Field::RentPending,
    Field::Landlord,
    Field::RentalIncome,
    Field::HousingAvailable,
    Field::MaintenanceDays,
    Field::BusinessOpeningCash,
    Field::BusinessClosingCash,
    Field::BusinessOpeningRent,
    Field::BusinessRevenue,
    Field::RailBuilt,
    Field::RailOperating,
    Field::FreightEscrow,
    Field::RailRevenue,
    Field::RailCapacity,
    Field::HeatingNeed,
    Field::HeatingServed,
    Field::NutritionNeed,
    Field::Miller,
    Field::BakingRemainder,
    Field::FarmHectares,
    Field::HarvestedThisYear,
    Field::OpeningGrossIncome,
    Field::PriceQuote,
    Field::IncomeForecast,
    Field::FoodPrice,
    Field::JobDaysRemaining,
    Field::EligibleWorkers,
    Field::CohortDelegate,
    Field::Infants,
    Field::Children,
    Field::YoungAdults,
    Field::OlderAdults,
    Field::Seniors,
    Field::CohortBirths,
    Field::BackgroundDeaths,
    Field::OccupationalDeaths,
    Field::FamineDeaths,
    Field::ColdDeaths,
    Field::ViolentDeaths,
    Field::CohortFamineExposure,
    Field::CohortColdExposure,
    Field::FemaleInfants,
    Field::FemaleChildren,
    Field::FemaleYoungAdults,
    Field::FemaleOlderAdults,
    Field::FemaleSeniors,
    Field::RecoveringMothers,
    Field::GrainReserve,
    Field::GrainQuote,
    Field::GrainSales,
    Field::ExpectedGrainSales,
    Field::RoadFreight,
    Field::CartageMinutes,
    Field::CartageIncome,
    Field::CartagePayable,
    Field::CrewMinutes,
    Field::MaintenanceWork,
    Field::ConstructionDaysRemaining,
    Field::GrainReviewEarnings,
    Field::GrainReviewMinutes,
    Field::GrainReviewSales,
    Field::PrimaryRetailUnfilled,
    Field::UncappedWage,
    Field::FinishedToday,
    Field::DeliveryEscrow,
    Field::OutboundFreight,
    Field::MillSteamAccess,
    Field::BreadShop,
    Field::StorageSpace,
    Field::StorageWanted,
    Field::PremisesRent,
    Field::ForeignCredit,
    Field::ForeignOrders,
    Field::ForeignPrice,
    Field::PoorRate,
    Field::PoorRelief,
    Field::PublicFunds,
    Field::PublicRevenue,
    Field::MedicalCare,
    Field::MedicalOfficers,
    Field::MedicalMinutes,
    Field::PublicPay,
    Field::PublicWages,
    Field::PublicClaims,
    Field::BatchesFinished,
    Field::OpeningMinutes,
    Field::UnionStanding,
    Field::Grievance,
    Field::MarkedWorkers,
    Field::Dispute,
    Field::DisputeDays,
    Field::AgreedWage,
    Field::EmployerTactic,
    Field::Workforce,
    Field::UnionMembers,
    Field::StruckFirms,
    Field::StruckMembers,
    Field::AgreedFirms,
    Field::BeatenFirms,
    Field::UnionClustering,
    Field::StrikeFund,
    Field::Intimidation,
    Field::Notoriety,
    Field::PartingWorkers,
    Field::PartingReason,
    Field::SplitsFrom,
    Field::JoinsGroup,
];

fn snake(field: Field) -> String {
    format!("{field:?}")
        .chars()
        .flat_map(|letter| {
            letter
                .is_uppercase()
                .then_some('_')
                .into_iter()
                .chain(letter.to_lowercase())
        })
        .skip(1)
        .collect()
}

fn check(scenario: &Scenario) {
    let state = scenario.layout();
    let [actors, firms] = [actor_layout(state), firm_layout(state)];
    let cells = logical_cells(&actors, &firms);
    let expect = |index: usize, column: ColumnId, key: usize| {
        assert_eq!(
            cells[index],
            LedgerCell {
                column,
                key: key as u32,
            }
        );
    };
    assert_eq!(cells.len(), state.fields());
    assert_eq!(FIELDS.len() + Good::COUNT, TRANSIT_FIELDS);
    FIELDS.iter().enumerate().for_each(|(index, &field)| {
        let good = Good::ALL
            .into_iter()
            .position(|good| Field::inventory(good) as usize == index);
        let name = good.map_or_else(|| snake(field), |_| "inventory".to_string());
        assert_eq!(field as usize, index);
        let cell = LedgerCell::of(field);
        assert_eq!(cell.column.name, name);
        assert_eq!(cell.key as usize, good.unwrap_or(0));
        assert_eq!(cells[index], cell);
    });
    Good::ALL.into_iter().for_each(|good| {
        let at = good.index();
        ACCOUNTS.into_iter().for_each(|(account, column)| {
            expect(StateColumn::index(account.column(good)), column, at);
        });
        (0..state.ring()).for_each(|slot| {
            [
                (LayoutColumn::Shipment { good, slot }, actor::shipments::ID),
                (
                    LayoutColumn::Cartage { good, days: slot },
                    actor::awaiting_cartage::ID,
                ),
            ]
            .into_iter()
            .for_each(|(logical, column)| {
                expect(
                    state.column(logical).get(),
                    column,
                    at * state.ring() + slot,
                );
            });
        });
        RETAIL.into_iter().for_each(|(account, column)| {
            let logical = LayoutColumn::Retail { account, good };
            expect(state.column(logical).get(), column, at);
        });
    });
    [
        (RetailHistory::PriorSales, firm::prior_sales::ID),
        (RetailHistory::PriorUnfilled, firm::prior_unfilled::ID),
    ]
    .into_iter()
    .for_each(|(history, column)| expect(state.fields() - history.offset(), column, 0));
    (0..actors.span(actor::rail_ledger::ID).keys() as usize).for_each(|key| {
        let logical = state.column(LayoutColumn::RailCapacity(key));
        expect(logical.get(), actor::rail_ledger::ID, key);
    });
    CommercialAccount::ALL
        .into_iter()
        .take(firms.span(firm::brokerage::ID).keys() as usize)
        .enumerate()
        .for_each(|(key, account)| {
            let logical = state.column(LayoutColumn::Commercial(account));
            expect(logical.get(), firm::brokerage::ID, key);
        });
}

#[test]
fn every_logical_column_names_its_table_column_and_key() -> Result<()> {
    check(&Scenario::for_people(
        2000,
        GroupTarget::usual(2000),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?);
    [
        "railway",
        "institutions",
        "property",
        "baseline",
        "industrial",
    ]
    .into_iter()
    .try_for_each(|name| {
        let path = format!("{}/../../scenarios/{name}.json", env!("CARGO_MANIFEST_DIR"));
        let config: ScenarioConfig = serde_json::from_slice(&std::fs::read(path)?)?;
        check(&Scenario::new(config)?);
        Ok(())
    })
}

const HOUSEHOLDS: u32 = 600;
const SIGHTS: usize = 298;
const RUNS: [(Field, usize); 11] = [
    (Field::LaborMinutes, 7),
    (Field::FirstInputTicks, 2),
    (Field::FirstInput, 2),
    (Field::BasicLaborMinutes, 7),
    (Field::BasicFirstInputTicks, 2),
    (Field::BasicFirstInput, 2),
    (Field::FirstInputCost, 2),
    (Field::Infants, 5),
    (Field::CohortBirths, 8),
    (Field::BackgroundDeaths, 5),
    (Field::FemaleInfants, 5),
];

pub struct Sight;

impl Key for Sight {
    const COUNT: KeyCount = KeyCount::Fixed(SIGHTS as u32);
}

#[table]
pub struct Sample {
    actor: Ref<Actor>,
    good: u32,
    slot: u32,
    block: u32,
    seen: u32,
    sights: Indexed<Sight, u32>,
}

#[cube]
fn note(sample: &mut SampleRow, held: Ticks) {
    let at = sample.seen();
    sample.set_sights(At::<Sight>::new(at), held.extract(LOW_WORD));
    sample.set_seen(at + 1);
}

#[cube]
fn note_runs(sample: &mut SampleRow, actor: &ActorView) {
    for at in 0..7u32 {
        note(sample, actor.recipe(At::<Recipe>::new(at)));
    }
    for at in 0..2u32 {
        note(sample, actor.input_ticks(At::<InputTicks>::new(at)));
    }
    for at in 0..2u32 {
        note(sample, actor.inputs(At::<Inputs>::new(at)));
    }
    for at in 0..7u32 {
        note(sample, actor.basic_recipe(At::<BasicRecipe>::new(at)));
    }
    for at in 0..2u32 {
        note(
            sample,
            actor.basic_input_ticks(At::<BasicInputTicks>::new(at)),
        );
    }
    for at in 0..2u32 {
        note(sample, actor.basic_inputs(At::<BasicInputs>::new(at)));
    }
    for at in 0..2u32 {
        note(sample, actor.input_costs(At::<InputCosts>::new(at)));
    }
    for at in 0..5u32 {
        note(sample, actor.ages(At::<Ages>::new(at)));
    }
    for at in 0..8u32 {
        note(sample, actor.cohort_metrics(At::<CohortMetrics>::new(at)));
    }
    for at in 0..5u32 {
        note(sample, actor.deaths(At::<Deaths>::new(at)));
    }
    for at in 0..5u32 {
        note(sample, actor.female_ages(At::<FemaleAges>::new(at)));
    }
}

#[system(over = Sample)]
fn sample_ledger(mut sample: SampleRow, actors: Actors, firms: Firms) {
    let actor = actors.at(sample.actor());
    let firm = firms.of(sample.actor());
    let good = At::<EachGood>::new(sample.good());
    let slot = At::<RingSlot>::new(sample.slot());
    let block = At::<RailBlock>::new(sample.block());
    for field in FIELDS {
        let cell = comptime!(LedgerCell::of(field));
        note(
            &mut sample,
            actor.column::<Ticks>(comptime!(cell.column), comptime!(cell.key).runtime()),
        );
    }
    note_runs(&mut sample, &actor);
    note(&mut sample, actor.goods_used(good));
    note(&mut sample, actor.goods_transit(good));
    note(&mut sample, actor.goods_consumed(good));
    note(&mut sample, actor.household_output(good));
    note(&mut sample, actor.shipments(good, slot));
    note(&mut sample, actor.awaiting_cartage(good, slot));
    for ledger in 0..3u32 {
        note(
            &mut sample,
            actor.rail_ledger(At::<RailLedger>::new(ledger), block),
        );
    }
    note(&mut sample, firm.brokerage(At::<Brokerage>::new(0u32)));
    note(&mut sample, firm.brokerage(At::<Brokerage>::new(1u32)));
    note(&mut sample, firm.retail_quote(good));
    note(&mut sample, firm.retail_cost(good));
    note(&mut sample, firm.retail_demand(good));
    note(&mut sample, firm.retail_orders(good));
    note(&mut sample, firm.retail_sold(good));
    note(&mut sample, actor.retail_sold_final(good));
    note(&mut sample, firm.retail_rival(good));
    note(&mut sample, firm.retail_position(good));
    note(&mut sample, firm.retail_earmarked(good));
    note(&mut sample, firm.prior_sales());
    note(&mut sample, firm.prior_unfilled());
}

#[derive(Clone, Copy, Debug)]
struct Case {
    actor: usize,
    good: Good,
    slot: usize,
    block: usize,
}

impl Case {
    fn logical(self, layout: StateLayout, blocks: usize) -> Vec<usize> {
        let Self {
            good, slot, block, ..
        } = self;
        let column = |column: LayoutColumn| layout.column(column).get();
        (0..FIELDS.len())
            .chain(
                RUNS.into_iter()
                    .flat_map(|(first, members)| first as usize..first as usize + members),
            )
            .chain(
                ACCOUNTS
                    .into_iter()
                    .skip(1)
                    .map(|(account, _)| account.column(good).index()),
            )
            .chain([
                column(LayoutColumn::Shipment { good, slot }),
                column(LayoutColumn::Cartage { good, days: slot }),
            ])
            .chain((0..3).map(|ledger| column(LayoutColumn::RailCapacity(ledger * blocks + block))))
            .chain(
                CommercialAccount::ALL
                    .into_iter()
                    .map(|account| column(LayoutColumn::Commercial(account))),
            )
            .chain(
                RetailAccount::ALL
                    .into_iter()
                    .map(|account| column(LayoutColumn::Retail { account, good })),
            )
            .chain(
                RetailHistory::ALL
                    .into_iter()
                    .map(|history| layout.fields() - history.offset()),
            )
            .collect()
    }
}

fn firms_only(layout: StateLayout, column: usize) -> bool {
    let first = |column: LayoutColumn| layout.column(column).get();
    let tail = first(LayoutColumn::Commercial(CommercialAccount::ALL[0]));
    let sold = first(LayoutColumn::Retail {
        account: RetailAccount::SoldFinal,
        good: Good::ALL[0],
    });
    column >= tail && !(sold..sold + Good::COUNT).contains(&column)
}

#[test]
fn rules_and_checkpoints_agree_on_every_ledger_cell_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut config = Scenario::industrial(HOUSEHOLDS, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.commercial_networks = CommercialNetworks::Relationships;
    config.railway.length_unit = 1;
    let scenario = Scenario::new(config)?;
    let layout = scenario.layout();
    let state = scenario.initial()?;
    let config = Configured::new(&device, &scenario, &state);
    let mut world = World::new(
        &device,
        Opening {
            scenario,
            capacity: state.actors.len(),
            state,
            config,
            balances: Vec::new(),
        },
    )?;
    let first_firm = world.config().first_firm as usize;
    let origin = world.table(Firm::NAME).origin;
    let rows = world.metadata.actors.len();
    let blocks = world.extents.count(RailBlock::COUNT) as usize;
    assert!(0 < origin && origin < first_firm && first_firm < rows);
    assert!(blocks > 1, "{blocks} rail block");
    let values = (0..layout.fields() * rows)
        .map(
            |cell| match firms_only(layout, cell / rows) && cell % rows < origin {
                true => 0,
                false => cell as u64 + 1,
            },
        )
        .collect::<StateValues>();
    world.write_state(&values);
    assert!(world.ledger(Version::Live)? == values);
    let cases = [5, origin - 1, origin, origin + 1, first_firm, rows - 1]
        .into_iter()
        .flat_map(|actor| {
            [
                (Good::Grain, 0, 0),
                (Good::Tools, 1, 1),
                (Good::Fodder, layout.ring() - 1, blocks - 1),
            ]
            .map(|(good, slot, block)| Case {
                actor,
                good,
                slot,
                block,
            })
        })
        .collect::<Vec<_>>();
    let samples = TableStore::filled::<Sample, SampleMirror, _>(
        &device,
        cases.iter().copied(),
        |samples, row, case| {
            samples.set_actor(row, case.actor as u32);
            samples.set_good(row, case.good.index() as u32);
            samples.set_slot(row, case.slot as u32);
            samples.set_block(row, case.block as u32);
        },
    );
    world.beside([samples.clone()]).play().run(sample_ledger);
    world.check()?;
    let samples = SampleMirror::from(samples.download(&device)?);
    cases.into_iter().enumerate().for_each(|(row, case)| {
        let logical = case.logical(layout, blocks);
        assert_eq!(samples.seen(row) as usize, SIGHTS);
        assert_eq!(logical.len(), SIGHTS);
        logical.into_iter().enumerate().for_each(|(at, column)| {
            assert_eq!(
                u64::from(samples.sights(row, at)),
                values.at(column * rows + case.actor),
                "{case:?} logical column {column}"
            );
        });
    });
    Ok(())
}
