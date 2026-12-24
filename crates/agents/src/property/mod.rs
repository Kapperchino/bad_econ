pub mod enclosure;
pub mod landlords;
pub mod lettings;
pub mod premises;
pub mod rent;

use crate::households::home_production::SpareTime;
use crate::*;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    schedule::Schedule,
    system,
    table::{Ref, Unique},
};
use bad_econ_domain::{
    Scenario,
    codes::word_codes,
    enterprise::EnterpriseModel,
    food::WheatHusbandry,
    industry::ProductionScale,
    property::{ProjectStatus, PropertyUse},
};
use bad_econ_world::{
    business::{machine_shortfall, merchant, operating},
    host::Control,
    stock::{consume_final, each_good, use_input},
    subsystem::{Hosted, Placed, Slot},
    tables::{Actor, ActorRow, ActorView, Actors, Region, RegionRow, RegionView, Regions},
};

word_codes! {
    #[derive(Clone, Copy)]
    enum ConsolidationState {
        Ineligible = 0,
        Building = 1,
        Ready = 2,
    }
}

#[system(over = Actor)]
fn register_property(mut site: ActorRow, profiles: Profiles<Reading>, regions: Regions) {
    let held = site.id().row();
    let current = site.property_region().extract(LOW_WORD);
    let mut selected = current;
    for region in 0..regions.count() {
        let area = regions.at(Ref::<Region>::new(region));
        selected = select(
            current == 0 && contains(&area, &profiles, held),
            region + 1,
            selected,
        );
    }
    site.set_property_region(ticks(selected, 0));
    let purpose = usage(&profiles, &site.view());
    site.set_code(purpose);
    let kind = profiles.at(Ref::beside(site.id())).kind();
    let status = site.code::<EnterpriseState>();
    let abandoned = select(
        kind.is_household(),
        site.estate_settled().extract(LOW_WORD) > 0,
        status.at_least(EnterpriseState::Liquidating),
    );
    if abandoned && project_open(&site.view()) {
        site.set_requested_plots(zero());
        site.set_reserved_plots(zero());
        site.set_construction_remaining(zero());
        site.set_requested_work(zero());
        site.set_construction_days_remaining(zero());
        site.set_code(Code::<ProjectStatus>::of(ProjectStatus::Cancelled));
    }
}

#[system(over = Region)]
fn allocate_land(
    area: RegionRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
) {
    let area = area.view();
    let control = &mut control.words;
    let region = area.id().row();
    let capacity = ticks(area.plots(), 0);
    let mut occupied = zero();
    for holder in 0..config.actors {
        let site = actors.live(Ref::<Actor>::new(holder));
        if site.property_region().extract(LOW_WORD) == region + 1 {
            occupied = plus(occupied, site.occupied_plots()).record(control);
            occupied = plus(occupied, site.reserved_plots()).record(control);
        }
    }
    if lt(capacity, occupied) {
        KernelFaults::new(comptime!(FaultFlags::PROPERTY_CAPACITY)).record(control);
    }
    let mut free = positive(capacity, occupied);
    for holder in 0..config.actors {
        let site = actors.at(Ref::<Actor>::new(holder));
        if site.property_region().extract(LOW_WORD) == region + 1 {
            free = reserve(&mut landholder(&actors, holder), free);
        }
    }
    for holder in 0..config.actors {
        if profiles.at(Ref::new(holder)).kind().is_household() && contains(&area, &profiles, holder)
        {
            free = allocate_plots(&mut landholder(&actors, holder), free);
        }
    }
}

#[system(over = Actor)]
pub fn build_property(
    mut site: ActorRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    mut control: Control,
) {
    if profiles
        .at(Ref::beside(site.id()))
        .kind()
        .produces(Good::Housing)
    {
        let due = landlords::maintenance_due(&config, &site.view());
        premises::repair(&mut site, due);
    }
    premises::maintain(&profiles, &mut site);
    install_machines(&config, &profiles, &mut site);
    let stock = site.inventory(each_good(good_word(Good::Construction)));
    let work = if building(&site.view()) {
        advance_construction(&config, &profiles, &mut site, stock, &mut control.words)
    } else {
        zero()
    };
    let unused = minus(stock, work);
    if !equal(unused, zero()) {
        consume_final(&mut site, good_word(Good::Construction), unused, unused);
    }
}

pub fn schedule_regions<C: Hosted>(schedule: &mut Schedule<C>, scenario: &Scenario) {
    scenario.config().property.iter().for_each(|_| {
        schedule
            .stage("register_property", register_property)
            .within(Phase::Opening, Slot::Main)
            .stage("allocate_land", allocate_land)
            .within(Phase::Opening, Slot::Main);
    });
}

#[cube]
fn consolidation_status(config: &EconomyConfig, farm: &ActorView) -> Code<ConsolidationState> {
    let output = farm.output_ticks().extract(LOW_WORD);
    let labor = farm.labor_minutes().extract(LOW_WORD);
    let operating = operating(farm);
    let producer = farm.code::<EnterpriseModel>().is(EnterpriseModel::Producer);
    let completed = !project_open(farm);
    let labor_efficient =
        if comptime!(config.food.commercial_wheat == WheatHusbandry::NorfolkFourCourse)
            && config.home.seasonal()
        {
            output * 365 * config.home.cultivation_minutes
                > labor * farming::CropCalendar::new(config).paid_days(good_word(Good::Grain))
        } else {
            output * config.home.cultivation_minutes > labor
        };
    Code::<ConsolidationState>::select(
        operating
            && producer
            && output * 365 > config.home.annual_yield_per_plot
            && labor_efficient,
        Code::<ConsolidationState>::select(
            completed,
            Code::<ConsolidationState>::of(ConsolidationState::Ready),
            Code::<ConsolidationState>::of(ConsolidationState::Building),
        ),
        Code::<ConsolidationState>::of(ConsolidationState::Ineligible),
    )
}

#[cube]
fn landholder(actors: &Actors, holder: u32) -> ActorRow {
    actors.claim(Unique::<Actor>::assume(Ref::<Actor>::new(holder)))
}

#[cube]
fn contains(region: &RegionView, profiles: &Profiles<Reading>, actor: u32) -> bool {
    let place = profiles.at(Ref::new(actor)).location();
    let x = place.x;
    let y = place.y;
    x >= region.lower_x() && y >= region.lower_y() && x < region.upper_x() && y < region.upper_y()
}

#[cube]
fn discard_grain(site: &mut ActorRow) {
    let grain = site.inventory(each_good(good_word(Good::Grain)));
    use_input(site, good_word(Good::Grain), grain, grain);
}

#[cube]
pub fn scale_output(site: &mut ActorRow, output: Ticks, control: &mut [u32]) -> Ticks {
    let plots = site.occupied_plots().extract(LOW_WORD);
    if plots > 1 {
        let mut bonus = 0u32;
        #[unroll]
        for level in 1..comptime!(ProductionScale::MAX_DOUBLINGS + 1) {
            bonus += select(
                plots >= 1u32 << level,
                comptime!(ProductionScale::BONUS_PER_DOUBLING),
                0u32,
            );
        }
        let whole = divide(output, POLICY_SCALE);
        let fraction = minus(output, times(whole, POLICY_SCALE).record(control));
        let carried = site.scale_remainder().extract(LOW_WORD);
        let fractional = fraction.extract(LOW_WORD) * bonus + carried;
        let extra = plus(
            times(whole, bonus).record(control),
            ticks(fractional / POLICY_SCALE, 0),
        )
        .record(control);
        let scaled = plus(output, extra).record(control);
        site.set_scale_remainder(ticks(fractional % POLICY_SCALE, 0));
        scaled
    } else {
        output
    }
}

#[cube]
fn usage(profiles: &Profiles<Reading>, site: &ActorView) -> Code<PropertyUse> {
    let kind = profiles.at(Ref::beside(site.id())).kind();
    let natural = comptime!(
        Good::ALL
            .into_iter()
            .filter(|good| good.kind() == bad_econ_domain::GoodKind::Natural)
            .fold(0u32, |mask, good| mask | (1 << good as u32))
    );
    let usage = Code::<PropertyUse>::select(
        natural & (1u32 << kind.bits()) != 0,
        Code::<PropertyUse>::of(PropertyUse::Farm),
        Code::<PropertyUse>::of(PropertyUse::Factory),
    );
    let usage = Code::<PropertyUse>::select(
        merchant(site),
        Code::<PropertyUse>::of(PropertyUse::Store),
        usage,
    );
    Code::<PropertyUse>::select(
        kind.is_household() || kind.produces(Good::Housing),
        Code::<PropertyUse>::of(PropertyUse::Housing),
        usage,
    )
}

#[cube]
fn project_open(site: &ActorView) -> bool {
    let status = site.code::<ProjectStatus>();
    status.is(ProjectStatus::Requested) || status.is(ProjectStatus::Building)
}

#[cube]
pub(crate) fn extend_construction(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    site: &mut ActorRow,
    plots: u32,
    work: u32,
) {
    let days = construction_days(profiles, &site.view());
    let active = project_open(&site.view());
    let left = select(
        active,
        site.construction_days_remaining().extract(LOW_WORD),
        days,
    );
    site.set_construction_days_remaining(ticks(left, 0));
    match comptime!(config.property) {
        PropertyModel::Regional => {
            let requested = site.requested_plots().extract(LOW_WORD);
            let pending = site.requested_work().extract(LOW_WORD);
            site.set_requested_plots(ticks(requested + plots, 0));
            site.set_requested_work(ticks(pending + work, 0));
            let status = Code::<ProjectStatus>::select(
                active,
                site.code::<ProjectStatus>(),
                Code::<ProjectStatus>::of(ProjectStatus::Requested),
            );
            site.set_code(status);
        }
        PropertyModel::Implicit => {
            let remaining = select(active, site.construction_remaining().extract(LOW_WORD), 0);
            site.set_construction_remaining(ticks(remaining + work, 0));
            site.set_code(Code::<ProjectStatus>::of(ProjectStatus::Building));
        }
    }
}

#[cube]
fn construction_days(profiles: &Profiles<Reading>, site: &ActorView) -> u32 {
    let purpose = usage(profiles, site);
    let days = select(
        purpose.is(PropertyUse::Factory),
        comptime!(PropertyUse::Factory.construction_days()),
        comptime!(PropertyUse::Store.construction_days()),
    );
    let days = select(
        purpose.is(PropertyUse::Farm),
        comptime!(PropertyUse::Farm.construction_days()),
        days,
    );
    select(
        purpose.is(PropertyUse::Housing),
        comptime!(PropertyUse::Housing.construction_days()),
        days,
    )
}

#[cube]
pub fn authorized(config: &EconomyConfig, regions: &Regions, site: &ActorView, owner: u32) -> bool {
    let mut allowed = true;
    if comptime!(config.property == PropertyModel::Regional) {
        let region = site.property_region().extract(LOW_WORD);
        allowed = false;
        if region > 0 {
            let landowner = regions.at(Ref::<Region>::new(region - 1)).landowner();
            allowed = landowner.row() == owner;
        }
    }
    allowed
}

#[cube]
fn reserve(site: &mut ActorRow, available: Ticks) -> Ticks {
    let mut free = available;
    let requested = site.requested_plots();
    if !equal(requested, zero()) && !lt(free, requested) {
        free = minus(free, requested);
        let reserved = site.reserved_plots().extract(LOW_WORD);
        let remaining = site.construction_remaining().extract(LOW_WORD);
        let work = site.requested_work().extract(LOW_WORD);
        site.set_reserved_plots(ticks(reserved + requested.extract(LOW_WORD), 0));
        site.set_construction_remaining(ticks(remaining + work, 0));
        site.set_requested_plots(zero());
        site.set_requested_work(zero());
        site.set_code(Code::<ProjectStatus>::of(ProjectStatus::Building));
    }
    free
}

#[cube]
fn allocate_plots(site: &mut ActorRow, free: Ticks) -> Ticks {
    let plots = site.land_plots();
    let settled = site.estate_settled().extract(LOW_WORD);
    let retained = select(!lt(free, plots) && settled == 0, plots, zero());
    let lost = select(settled == 0, minus(plots, retained), zero());
    site.set_land_plots(retained);
    site.add_displaced_plots(lost);
    let work = site.crop_work();
    site.set_crop_work(select(equal(retained, zero()), zero(), work));
    if !equal(lost, zero()) {
        discard_grain(site);
    }
    minus(free, retained)
}

#[cube]
pub fn construction_due(site: &ActorView) -> Ticks {
    select(building(site), site.construction_remaining(), zero())
}

#[cube]
fn building(site: &ActorView) -> bool {
    site.code::<ProjectStatus>().is(ProjectStatus::Building)
        && site
            .code::<EnterpriseState>()
            .before(EnterpriseState::Liquidating)
}

#[cube]
pub fn bring_tools(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    site: &mut ActorRow,
    owner: &mut ActorRow,
) {
    let tools = each_good(good_word(Good::Tools));
    let owned = owner.inventory(tools);
    let missing = ticks(machine_shortfall(config, profiles, &site.view()), 0);
    let wanted = positive(missing, site.inventory(tools));
    let brought = minimum(wanted, owned);
    owner.set_inventory(tools, minus(owned, brought));
    site.add_inventory(tools, brought);
}

#[cube]
pub fn build_by_hand(config: &EconomyConfig, site: &mut ActorRow, owner: &mut ActorRow) {
    let spare = SpareTime::of(&owner.view());
    let work = minimum(
        construction_due(&site.view()),
        ticks(spare.minutes() / config.building_minutes, 0),
    );
    let remaining = site.construction_remaining();
    site.set_construction_remaining(minus(remaining, work));
    site.add_installed_capital(work);
    spare.keep(
        owner,
        spare.minutes() - work.extract(LOW_WORD) * config.building_minutes,
    );
}

#[cube]
fn install_machines(config: &EconomyConfig, profiles: &Profiles<Reading>, site: &mut ActorRow) {
    let shortfall = machine_shortfall(config, profiles, &site.view());
    let stock = site.inventory(each_good(good_word(Good::Tools)));
    let installed = minimum(stock, ticks(shortfall, 0));
    if !equal(installed, zero()) {
        use_input(site, good_word(Good::Tools), stock, installed);
        let fitted = site.installed_tools().extract(LOW_WORD);
        site.set_installed_tools(ticks(fitted + installed.extract(LOW_WORD), 0));
    }
}

#[cube]
fn advance_construction(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    site: &mut ActorRow,
    stock: Ticks,
    control: &mut [u32],
) -> Ticks {
    let equipped = machine_shortfall(config, profiles, &site.view()) == 0;
    let remaining = site.construction_remaining();
    let work = minimum(stock, remaining);
    if !equal(work, zero()) {
        use_input(site, good_word(Good::Construction), stock, work);
        site.set_construction_remaining(minus(remaining, work));
        site.add_installed_capital(work);
    }
    let days = max(site.construction_days_remaining().extract(LOW_WORD), 1) - 1;
    site.set_construction_days_remaining(ticks(days, 0));
    if days == 0 && equal(work, remaining) && equipped {
        finish_construction(config, profiles, site, control);
    }
    work
}

#[cube]
fn finish_construction(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    site: &mut ActorRow,
    control: &mut [u32],
) {
    let days = construction_days(profiles, &site.view());
    let profile = profiles.at(Ref::beside(site.id()));
    let plots = site.occupied_plots();
    let built = site.reserved_plots();
    let firm = !profile.kind().is_household();
    let workers = site.workers_per_plot().extract(LOW_WORD);
    let developed = plus(plots, built).record(control);
    let target = times(developed, workers).record(control);
    let capacity = profile.capacity();
    let regional = comptime!(config.property == PropertyModel::Regional);
    let expansion = select(
        firm && regional,
        positive(target, ticks(capacity, 0)),
        zero(),
    );
    site.add_pending_capacity(expansion);
    site.set_occupied_plots(developed);
    site.set_reserved_plots(zero());
    let pending = site.requested_plots().extract(LOW_WORD) > 0;
    site.set_construction_days_remaining(ticks(select(pending, days, 0), 0));
    site.set_code(Code::<ProjectStatus>::select(
        pending,
        Code::<ProjectStatus>::of(ProjectStatus::Requested),
        Code::<ProjectStatus>::of(ProjectStatus::Completed),
    ));
    let enterprise = site.code::<EnterpriseState>();
    site.set_code(Code::<EnterpriseState>::select(
        firm && enterprise.is(EnterpriseState::Forming),
        Code::<EnterpriseState>::of(EnterpriseState::Operating),
        enterprise,
    ));
}
