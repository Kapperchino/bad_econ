use bad_econ_compute::{gpu::random::mix, system::Constant};
use bad_econ_domain::{Statute, labor::LaborRelations, legislation::SETTING_SCALE};
use bad_econ_world::{configuration::scalar_launch, *};

pub(crate) const MILLION: u32 = 1_000_000;
const SOLITARY_REACH: u32 = 100;
const UNPROMPTED_JUSTICE: u32 = 50;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Chance {
    Joining = 0x4a4f_494e,
    Leaving = 0x4c45_4156,
    Pardon = 0x5041_5244,
    Informing = 0x5350_5945,
    Killing = 0x4b49_4c4c,
    Inquest = 0x4a55_5259,
    Temper = 0x5445_4d50,
    Protection = 0x5052_4f54,
}

scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy)]
    #[expand(derive(Clone, Copy))]
    pub(crate) struct LaborRules => LaborRulesLaunch {
        pub day: u32,
        pub organizing: u32,
        pub militancy: u32,
        pub recognition: u32,
        pub demand: u32,
        pub agreement_days: u32,
        pub dues: u32,
        pub hostile_owners: u32,
        pub informers: u32,
        pub blacklist_days: u32,
        pub ruthless_owners: u32,
        pub compensation_days: u32,
    }
}

impl Constant for LaborRules {}

impl LaborRules {
    pub fn new(policy: &LaborRelations, day: u32) -> Self {
        Self {
            day,
            organizing: policy.organizing.get(),
            militancy: policy.militancy.get(),
            recognition: policy.recognition.get(),
            demand: policy.demand.get(),
            agreement_days: policy.agreement_days,
            dues: policy.dues.get(),
            hostile_owners: policy.hostile_owners.get(),
            informers: policy.informers.get(),
            blacklist_days: policy.blacklist_days,
            ruthless_owners: policy.ruthless_owners.get(),
            compensation_days: policy.compensation_days,
        }
    }
}

#[cube]
pub(crate) fn below(draw: u32, limit: u32) -> u32 {
    u32::cast_from((u64::cast_from(draw) * u64::cast_from(limit)) >> 32u64)
}

#[cube]
impl LaborRules {
    pub fn draw(&self, config: &EconomyConfig, actor: u32, #[comptime] chance: Chance) -> u32 {
        mix(actor ^ mix(self.day ^ mix(config.checkout_seed ^ comptime!(chance as u32))))
    }

    pub fn happens(
        &self,
        config: &EconomyConfig,
        actor: u32,
        per_million: u32,
        #[comptime] chance: Chance,
    ) -> bool {
        below(self.draw(config, actor, chance), MILLION) < per_million
    }

    pub fn protects(&self, config: &EconomyConfig, worker: u32) -> bool {
        self.happens(
            config,
            worker,
            config.statutes.setting(Statute::UnionProtection) * (MILLION / SETTING_SCALE),
            Chance::Protection,
        )
    }

    pub fn temper(&self, config: &EconomyConfig, owner: u32) -> u32 {
        below(
            mix(owner ^ mix(config.checkout_seed ^ comptime!(Chance::Temper as u32))),
            POLICY_SCALE,
        )
    }

    pub fn joining(&self, grievance: u32, density: u32, intimidation: u32) -> u32 {
        let contact = SOLITARY_REACH + density * (POLICY_SCALE - SOLITARY_REACH) / POLICY_SCALE;
        self.organizing * grievance * contact / POLICY_SCALE * (POLICY_SCALE - intimidation)
            / POLICY_SCALE
    }

    pub fn leaving(&self, grievance: u32, intimidation: u32) -> u32 {
        self.organizing * intimidation * (POLICY_SCALE - grievance) / POLICY_SCALE
    }

    pub fn exposure(&self, config: &EconomyConfig, density: u32, notoriety: u32) -> u32 {
        let pursued =
            comptime!(UNPROMPTED_JUSTICE) + config.statutes.setting(Statute::LaborProtection);
        let watched = pursued * (POLICY_SCALE + notoriety) / POLICY_SCALE;
        min(
            watched * (POLICY_SCALE + density) / (2 * POLICY_SCALE),
            POLICY_SCALE,
        )
    }
}
