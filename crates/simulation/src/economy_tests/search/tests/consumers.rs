use super::*;
use bad_econ_core::{
    model, parameters,
    system::Config,
    table,
    table::{At, Key, KeyCount, Ref},
    testing::run_cases,
    world::TableStore,
};
use bad_econ_economy::market::{
    eligibility::{Marketplace, Trader},
    purses,
    search::quotes::{AvailableQuotes, QuoteSamples, ShopQuote, ShopQuoteMirror, ShopQuotes},
};
use bad_econ_world::tables::{Actor, Actors, Firms};

pub struct Sample;

impl Key for Sample {
    const COUNT: KeyCount = KeyCount::Fixed(HOUSEHOLD_SEARCH_SAMPLES);
}

#[table]
pub struct Rotation {
    length: u32,
    day: u32,
    household: u32,
    direct: Indexed<Sample, u32>,
    rotated: Indexed<Sample, u32>,
}

#[model]
fn rotate_samples(rotation: &mut Rotation) {
    let length = rotation.length;
    let day = rotation.day;
    let household = rotation.household;
    let rotated = QuoteSamples::new(length, day + household);
    let samples = min(length, HOUSEHOLD_SEARCH_SAMPLES);
    for sample in 0..samples {
        let offset = sample * (length / samples) + sample * (length % samples) / samples;
        let at = At::<Sample>::new(sample);
        rotation.direct[at] = (offset + day + household) % length;
        rotation.rotated[at] = rotated.member(sample);
    }
}

#[test]
fn fuel_sample_rotation_preserves_non_power_supplier_counts_and_wrapping_on_gpu() -> Result<()> {
    let mut cases = Vec::new();
    for length in [
        0,
        1,
        2,
        3,
        7,
        8,
        9,
        15,
        17,
        31,
        193,
        257,
        65_537,
        u32::MAX / 2,
        u32::MAX / 2 + 1,
        u32::MAX - 31,
        u32::MAX,
    ] {
        for day in [
            0,
            1,
            u32::MAX / 2,
            u32::MAX - 255,
            u32::MAX - 15,
            u32::MAX - 7,
            u32::MAX - 1,
            u32::MAX,
        ] {
            for household in [0, 1, 7, 31, 193, u32::MAX / 2, u32::MAX - 1, u32::MAX] {
                cases.push([length, day, household]);
            }
        }
    }
    for workgroup in [32, 256] {
        let device = device(workgroup)?;
        let rotations = run_cases::<Rotation, _>(
            &device,
            &cases,
            |rotations, row, &[length, day, household]| {
                rotations.set_length(row, length);
                rotations.set_day(row, day);
                rotations.set_household(row, household);
            },
            rotate_samples,
        )?;
        for (row, case) in cases.iter().enumerate() {
            for sample in 0..HOUSEHOLD_SEARCH_SAMPLES as usize {
                assert_eq!(
                    rotations.direct(row, sample),
                    rotations.rotated(row, sample),
                    "{case:?}, WG{workgroup}"
                );
            }
        }
    }
    Ok(())
}

#[table]
pub struct Offer {
    firm: Ref<Actor>,
    primary: u32,
    secondary: u32,
}

#[table]
pub struct Search {
    found: u32,
    first: u32,
}

#[parameters]
struct Sampling {
    origin: u32,
    #[fixed]
    source: QuoteSource,
}

#[model]
fn firm_offers(
    offer: &mut Offer,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    parameters: Config<EconomyParameters>,
) {
    let market = Marketplace::new(&tables, &config, &profiles);
    let seller = Trader::at(&actors, &firms, offer.firm.row());
    match const { parameters.value.market } {
        MarketFlag::Consumer(ConsumerMarket::Fuel) => {
            offer.primary = pricing::offered_price(&market, &seller, good_word(Good::Coal));
            offer.secondary = pricing::offered_price(&market, &seller, good_word(Good::Wood));
        }
        _ => {
            offer.primary =
                pricing::offered_price(&market, &seller, parameters.value.traded_good());
            offer.secondary = 0u32;
        }
    }
}

#[test]
fn indexed_quotes_refresh_from_funded_suppliers_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(3000, 42, Experiment::Baseline)?;
    let device = device(64)?;
    let mut state = scenario.initial()?;
    let mut simulation = Simulation::new(scenario, device.clone())?;
    let firms = state.actors.firm_indices().collect::<Vec<_>>();
    assert!(state.actors.len() >= 3 * firms.len());
    let quotes = purses::shop_quotes(&device, simulation.world.config());
    let offers = TableStore::filled::<Offer, OfferMirror, _>(
        &device,
        firms.iter().copied(),
        |offers, row, firm| offers.set_firm(row, firm as u32),
    );
    for good in [Good::Coal, Good::LuxuryClothes] {
        let parameters = simulation
            .markets()
            .first_round_parameters(Phase::ProvisionPurchase, Market::Consumer(good))?;
        for stock in [100_000, 0] {
            for &firm in &firms {
                for output in [good, Good::Wood] {
                    state.set(Field::inventory(output), firm, stock);
                }
                state.set(Field::Price, firm, firm as u64 + 1);
                state.set(Field::RetailOpen, firm, stock);
                state.set(Field::Sales, firm, 0);
            }
            simulation.world.write_state(&state.values);
            let stage = simulation.world.beside([quotes.clone(), offers.clone()]);
            stage.play().tune(parameters).run(purses::index_shop_prices);
            stage.play().tune(parameters).run(firm_offers);
            let places = stage.grouped::<FirmsByCell>()?.concat();
            let quotes = ShopQuoteMirror::from(quotes.download(&device)?);
            let offers = OfferMirror::from(offers.download(&device)?);
            assert_eq!(places.len(), firms.len());
            places.iter().enumerate().for_each(|(place, &firm)| {
                let offer = firms
                    .binary_search(&(firm as usize))
                    .expect("a listed firm");
                assert_eq!(quotes.primary(place), offers.primary(offer));
                assert_eq!(quotes.secondary(place), offers.secondary(offer));
            });
            assert_eq!(
                (0..firms.len()).any(|offer| offers.primary(offer) > 0),
                stock > 0
            );
        }
    }
    Ok(())
}

#[model]
fn sampled_offers(search: &mut Search, quotes: ShopQuotes, sampling: Sampling) {
    let rotation = QuoteSamples::new(quotes.count(), sampling.origin);
    let samples = rotation.count();
    let choices = AvailableQuotes::new(&rotation, &quotes, const { sampling.source });
    let first = (0u32..samples)
        .candidates::<AvailableQuotes<'_>>(&choices)
        .min_by(|i| {
            let quote = quotes.at(Ref::<ShopQuote>::new(rotation.member(i)));
            select(quote.primary() | quote.secondary() > 0, 0u32, u32::MAX)
        });
    let mut next = rotation.next(&quotes, search.id().row(), const { sampling.source });
    let mut found = samples;
    while next < samples && found == samples {
        let quote = quotes.at(Ref::<ShopQuote>::new(rotation.member(next)));
        if quote.primary() | quote.secondary() > 0 {
            found = next;
        }
        next = rotation.next(&quotes, next + 1, const { sampling.source });
    }
    search.found = found;
    search.first = select(first.key == 0, first.index, samples);
}

#[test]
fn quote_masks_preserve_each_next_funded_sample_and_wrapping_on_gpu() -> Result<()> {
    let device = device(64)?;
    let mut config = Scenario::industrial(3000, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.search_radius = config.map_size;
    config.firms = 200;
    let simulation = Simulation::new(Scenario::new(config)?, device.clone())?;
    assert_eq!(simulation.world.config().trading.cells(), 1);
    let width = HOUSEHOLD_SEARCH_SAMPLES as usize;
    for (firms, stride) in [
        (0usize, 1),
        (1, 1),
        (31, 257),
        (32, 19),
        (33, 19),
        (127, 19),
        (128, 1),
        (129, 19),
        (193, 19),
    ] {
        for outputs in [1u32, 2] {
            let quotes = TableStore::filled::<ShopQuote, ShopQuoteMirror, _>(
                &device,
                0..firms,
                |quotes, row, member| {
                    quotes.set_primary(row, u32::from((member + 1) % stride == 0));
                    quotes
                        .set_secondary(row, u32::from(outputs == 2 && (member + 2) % stride == 0));
                },
            );
            let searches = TableStore::cleared::<Search>(&device, width);
            let stage = simulation.world.beside([quotes, searches.clone()]);
            stage.play().run(purses::mask_shop_prices);
            for origin in [0, firms.saturating_sub(1) as u32, u32::MAX] {
                let found = |source| {
                    stage
                        .play()
                        .tune(Sampling { origin, source })
                        .run(sampled_offers);
                    let values = searches.download(&device)?;
                    let report = SearchMirror::from(values.clone());
                    assert_eq!(report.first(0), report.found(0));
                    Ok::<_, anyhow::Error>(values)
                };
                assert_eq!(
                    found(QuoteSource::Masked)?,
                    found(QuoteSource::Indexed)?,
                    "{firms} firms, {outputs} outputs, stride {stride}, origin {origin}"
                );
            }
        }
    }
    Ok(())
}
