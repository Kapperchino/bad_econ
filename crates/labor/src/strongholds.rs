use crate::{
    employers::Local,
    rules::{Chance, LaborRules, MILLION, SOLITARY_REACH},
    workers::{density, portion},
};
use bad_econ_core::groups::turnout;
use bad_econ_domain::labor::{Dispute, EmployerTactic};
use bad_econ_world::{labor::Workplace, tables::ActorView, *};

const TURNOVER: u32 = 30;
const URN_STEPS: u32 = 256;
const SMALLEST: f32 = 1e-6;
const AFFINITY: f32 = SOLITARY_REACH as f32 / (POLICY_SCALE - SOLITARY_REACH) as f32;

#[derive(CubeType, Clone, Copy)]
pub(crate) struct Strongholds {
    pub firms: u32,
    pub members: u32,
}

#[derive(CubeType, Clone, Copy)]
pub(crate) struct Quorum {
    pub gather: u32,
    pub keep: u32,
}

#[cube]
fn fewest(local: &Local, share: u32) -> u32 {
    let needed = quotient_up(
        u64::cast_from(local.workforce) * u64::cast_from(share),
        u64::cast_from(local.firms) * u64::cast_from(POLICY_SCALE),
    );
    max(u32::cast_from(needed), 1)
}

#[cube]
impl Quorum {
    pub fn of(firm: &ActorView, local: &Local, rules: &LaborRules) -> Self {
        let gather = fewest(local, rules.recognition);
        let settled = Workplace::of(firm).dispute;
        Quorum {
            gather,
            keep: select(
                settled.is(Dispute::Strike) || settled.is(Dispute::Agreement),
                fewest(local, rules.recognition.div_ceil(2)),
                gather,
            ),
        }
    }
}

#[cube]
fn on_the_brink(staff: f32, firms: u32, members: u32, gather: u32) -> f32 {
    let affinity = staff * comptime!(AFFINITY);
    let elsewhere = f32::cast_from(firms - 1) * affinity;
    let last = gather - 1;
    let mut share = 1.0f32;
    for taken in last - min(last, URN_STEPS)..last {
        let left = f32::cast_from(members - min(taken, members));
        let pull = left * (affinity + f32::cast_from(taken))
            / (f32::cast_from(taken + 1) * max(left - 1.0 + elsewhere, comptime!(SMALLEST)));
        share = share * pull / (1.0 + share * pull);
    }
    share
}

#[cube]
fn net_gain(moves: f32) -> f32 {
    moves / (1.0 + comptime!(core::f32::consts::PI) * moves).sqrt()
}

#[cube]
fn joining(firm: &ActorView, rules: &LaborRules, local: &Local, density: u32) -> u32 {
    rules.joining(
        local.grievance,
        min(density, POLICY_SCALE),
        firm.intimidation().extract(LOW_WORD),
    )
}

#[cube]
impl Strongholds {
    pub fn today(
        config: &EconomyConfig,
        firm: &ActorView,
        rules: &LaborRules,
        local: &Local,
        quorum: &Quorum,
    ) -> Self {
        Self::remembered(config, firm, rules, local)
            .held(quorum.keep)
            .spread(config, firm, rules, local, quorum.gather)
    }

    fn remembered(
        config: &EconomyConfig,
        firm: &ActorView,
        rules: &LaborRules,
        local: &Local,
    ) -> Self {
        let place = Workplace::of(firm);
        let firms = min(place.organized, local.firms);
        let before = firm.organized_members().extract(LOW_WORD);
        let gone = turnout(
            rules.draw(config, firm.id().row(), Chance::Drifting),
            before,
            comptime!(TURNOVER) + select(place.tactic.is(EmployerTactic::Bust), rules.informers, 0),
            POLICY_SCALE,
        );
        let stayed = select(place.struck(), local.pickets, before - min(gone, before));
        let staff = max(portion(local.workforce, firms, local.firms), stayed);
        let hired = select(
            place.struck(),
            0,
            comptime!(TURNOVER * (MILLION / POLICY_SCALE) / POLICY_SCALE)
                * density(local.members, local.workforce),
        );
        let joined = turnout(
            rules.draw(config, firm.id().row(), Chance::Gathering),
            staff - stayed,
            hired + joining(firm, rules, local, density(stayed, staff)),
            MILLION,
        );
        Strongholds {
            firms,
            members: select(
                firms == local.firms,
                local.members,
                min(stayed + joined, local.members),
            ),
        }
    }

    fn held(self, keep: u32) -> Self {
        let firms = min(self.firms, self.members / keep);
        let scattered = (self.firms - firms) * (keep - 1);
        Strongholds {
            firms,
            members: select(
                firms == 0,
                0,
                max(self.members - min(scattered, self.members), firms * keep),
            ),
        }
    }

    fn spread(
        self,
        config: &EconomyConfig,
        firm: &ActorView,
        rules: &LaborRules,
        local: &Local,
        gather: u32,
    ) -> Self {
        let firms = local.firms - self.firms;
        let members = local.members - self.members;
        let certain = min(members - min(firms * (gather - 1), members), firms);
        let possible = min(members / gather, firms);
        let mut fresh = certain;
        if certain < possible {
            let staff = f32::cast_from(local.workforce) / f32::cast_from(local.firms);
            let last = gather - 1;
            let others = max(staff - f32::cast_from(last), 0.0);
            let reached = u32::cast_from(f32::cast_from(last * POLICY_SCALE) / staff);
            let joining =
                f32::cast_from(joining(firm, rules, local, reached)) / comptime!(MILLION as f32);
            let share = comptime!(TURNOVER as f32 / POLICY_SCALE as f32);
            let hired = share * f32::cast_from(members) / f32::cast_from(firms);
            let thinned = select(
                last > 0,
                share * others * f32::cast_from(rules.recognition) / comptime!(POLICY_SCALE as f32),
                0.0,
            );
            let chance = on_the_brink(staff, firms, members, gather)
                * net_gain(others * joining + hired + thinned);
            fresh = clamp(
                turnout(
                    rules.draw(config, firm.id().row(), Chance::Spreading),
                    firms,
                    u32::cast_from(min(chance, 1.0) * comptime!(MILLION as f32)),
                    MILLION,
                ),
                certain,
                possible,
            );
        }
        let grown = self.firms + fresh;
        Strongholds {
            firms: grown,
            members: select(
                grown == local.firms,
                local.members,
                self.members + min(fresh * gather, members),
            ),
        }
    }
}
