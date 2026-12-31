use crate::{
    rules::{Chance, LaborRules, MILLION},
    workers::{density, portion},
};
use bad_econ_core::groups::{picked, turnout};
use bad_econ_domain::labor::{Dispute, EmployerTactic};
use bad_econ_world::{
    business::{distributor, shop, unit_crew},
    tables::{ActorView, Chapter, ChapterRow, Chapters},
    *,
};

const TURNOVER: u32 = 15;
const LOTS: u32 = 1 << 16;
const STEP: u32 = 0x9e37_79b9;

#[value]
#[derive(Clone, Copy)]
pub(crate) struct Staff {
    pub workers: u32,
    counters: u32,
    crew: u32,
}

#[calculation]
impl Staff {
    pub fn of(profile: &ProfileView<Reading>, firm: &ActorView, workers: u32) -> Self {
        let capacity = profile.typical_capacity();
        let dealer = max(1, (capacity * 3 + 2) / 5);
        let store = min(unit_crew(firm), max(capacity, 1));
        let per_site = select(distributor(firm), dealer, capacity);
        Staff {
            workers,
            counters: select(shop(firm), min(profile.firms(), workers), 0),
            crew: select(shop(firm), store - 1, per_site),
        }
    }

    fn within(&self, first_firms: u32, firms: u32) -> u32 {
        let counters = min(self.counters, first_firms);
        let remaining = self.workers - self.counters;
        let crewed = min(remaining, first_firms * self.crew);
        counters + max(portion(remaining, first_firms, firms), crewed)
    }
}

#[value]
#[derive(Clone, Copy)]
pub(crate) struct Local {
    pub firms: u32,
    pub staff: Staff,
    pub members: u32,
    pub pickets: u32,
    pub grievance: u32,
    pub endurance: u32,
}

#[value]
#[derive(Clone, Copy)]
pub(crate) struct Site {
    pub draw_key: u32,
    pub firms: u32,
    pub staff: u32,
}

#[calculation]
fn row_of(rules: &LaborRules, firm: u32, place: u32) -> Ref<Chapter> {
    Ref::<Chapter>::new(firm * rules.chapters + place)
}

#[calculation]
impl Site {
    pub fn of(rules: &LaborRules, actor: u32, staff: &Staff, firms: u32, place: u32) -> Self {
        let sites = min(firms, rules.chapters);
        let larger = firms % sites;
        let before = place * (firms / sites) + min(place, larger);
        let own = select(place < sites, firms / sites + ((place < larger) as u32), 0);
        let first = min(before, firms);
        Site {
            draw_key: actor + place * const { STEP },
            firms: own,
            staff: staff.within(first + own, firms) - staff.within(first, firms),
        }
    }

    pub fn quorum(&self, share: u32) -> u32 {
        let needed = quotient_up(
            (self.staff as u64) * (share as u64),
            (max(self.firms, 1) as u64) * (POLICY_SCALE as u64),
        );
        max(needed as u32, 1) * self.firms
    }
}

#[value]
#[derive(Clone, Copy)]
pub(crate) struct Standing {
    pub members: u32,
    pub dispute: u32,
    pub days: u32,
    pub wage: u32,
    pub fear: u32,
    pub notoriety: u32,
}

#[calculation]
impl Standing {
    pub fn load(chapters: &Chapters, rules: &LaborRules, firm: u32, place: u32) -> Self {
        let chapter = chapters.claim_at(row_of(rules, firm, place));
        Standing {
            members: chapter.members(),
            dispute: chapter.dispute(),
            days: chapter.days(),
            wage: chapter.wage(),
            fear: chapter.fear(),
            notoriety: chapter.notoriety(),
        }
    }

    pub fn store(
        &self,
        chapters: &Chapters,
        rules: &LaborRules,
        firm: u32,
        place: u32,
        hunted: u32,
    ) {
        let mut chapter: ChapterRow = chapters.claim_row(row_of(rules, firm, place));
        chapter.set_hunted(hunted);
        chapter.set_members(self.members);
        chapter.set_dispute(self.dispute);
        chapter.set_days(self.days);
        chapter.set_wage(self.wage);
        chapter.set_fear(self.fear);
        chapter.set_notoriety(self.notoriety);
    }

    pub fn is(&self, #[fixed] dispute: Dispute) -> bool {
        Code::<Dispute>::load(self.dispute).is(dispute)
    }

    pub fn struck(&self) -> bool {
        self.is(Dispute::Strike)
    }

    pub fn organized(&self, rules: &LaborRules, site: &Site) -> bool {
        let settled = self.struck() || self.is(Dispute::Agreement);
        let needed = select(
            settled,
            site.quorum(rules.recognition.div_ceil(2)),
            site.quorum(rules.recognition),
        );
        site.firms > 0 && self.members >= needed
    }

    pub fn recognized(&self, rules: &LaborRules, site: &Site) -> bool {
        site.firms > 0 && self.members >= site.quorum(rules.recognition)
    }

    pub fn demand(&self, firm: &ActorView, rules: &LaborRules) -> u32 {
        let wage = firm.wage.extract(LOW_WORD);
        select(
            self.struck(),
            self.wage,
            min(
                wage + max(wage * rules.demand / POLICY_SCALE, 1),
                MAXIMUM_WAGE,
            ),
        )
    }
}

#[calculation]
pub(crate) fn hunted(chapters: &Chapters, rules: &LaborRules, firm: u32, place: u32) -> u32 {
    chapters.claim_at(row_of(rules, firm, place)).hunted()
}

#[value]
struct Pull {
    stay: u32,
    room: u32,
    weight: u64,
}

#[value]
pub(crate) struct Roster {
    seat: u32,
    actor: u32,
    pub local: Local,
    leaving: u32,
    pub struck_firms: u32,
    striking: u32,
    losses: u32,
    staying: u32,
    arrivals: u32,
    departures: u32,
    room: u32,
    weight: u64,
}

#[calculation]
impl Roster {
    pub fn open(
        chapters: &Chapters,
        rules: &LaborRules,
        config: &EconomyConfig,
        firm: &ActorView,
        seat: u32,
        local: Local,
    ) -> Self {
        let busting = firm.code::<EmployerTactic>().is(EmployerTactic::Bust);
        let mut roster = Roster {
            seat,
            actor: firm.id().row(),
            local,
            leaving: const { TURNOVER * (MILLION / POLICY_SCALE) }
                + select(busting, rules.informers, 0) * (MILLION / POLICY_SCALE),
            struck_firms: 0u32,
            striking: 0u32,
            losses: 0u32,
            staying: 0u32,
            arrivals: 0u32,
            departures: 0u32,
            room: 0u32,
            weight: 0u64,
        };
        for place in 0..rules.chapters {
            let site = roster.site(rules, place);
            let standing = Standing::load(chapters, rules, seat, place);
            if standing.struck() {
                roster.struck_firms += site.firms;
                roster.striking += min(standing.members, site.staff);
            }
        }
        roster.losses = roster.striking - min(roster.striking, local.pickets);
        let striking = roster.striking;
        let losses = roster.losses;
        for place in 0..rules.chapters {
            let pull = roster.pull(chapters, rules, config, place);
            roster.staying += pull.stay;
            roster.room += pull.room;
            roster.weight += pull.weight;
        }
        roster.striking = striking;
        roster.losses = losses;
        roster.arrivals = local.members - min(local.members, roster.staying);
        roster.departures = roster.staying - min(local.members, roster.staying);
        roster
    }

    pub fn site(&self, rules: &LaborRules, place: u32) -> Site {
        Site::of(
            rules,
            self.actor,
            &self.local.staff,
            self.local.firms,
            place,
        )
    }

    fn pull(
        &mut self,
        chapters: &Chapters,
        rules: &LaborRules,
        config: &EconomyConfig,
        place: u32,
    ) -> Pull {
        let site = self.site(rules, place);
        let standing = Standing::load(chapters, rules, self.seat, place);
        let held = min(standing.members, site.staff);
        let leaving = self.leaving + rules.leaving(self.local.grievance, standing.fear);
        let mut gone = rules.turnout(
            config,
            site.draw_key,
            held,
            min(leaving, MILLION),
            Chance::Drifting,
        );
        if standing.struck() {
            gone = picked(
                rules.draw(config, site.draw_key, Chance::Drifting),
                self.losses,
                held,
                self.striking,
            );
            self.losses -= gone;
            self.striking -= held;
        }
        let stay = held - gone;
        let room = site.staff - stay;
        let hired = select(
            standing.struck(),
            0,
            const { TURNOVER } * density(self.local.members, self.local.staff.workers),
        );
        let joining = rules.joining(
            self.local.grievance,
            density(stay, site.staff),
            standing.fear,
        );
        Pull {
            stay,
            room,
            weight: (room as u64) * ((joining + hired + 1) as u64),
        }
    }

    pub fn deal(
        &mut self,
        chapters: &Chapters,
        rules: &LaborRules,
        config: &EconomyConfig,
        place: u32,
    ) -> u32 {
        let Pull { stay, room, weight } = self.pull(chapters, rules, config, place);
        let key = self.site(rules, place).draw_key;
        let draw = rules.draw(config, key, Chance::Gathering);
        let elsewhere = self.room - room;
        let odds = quotient(weight * (const { LOTS } as u64), max(self.weight, 1u64));
        let came = clamp(
            turnout(draw, self.arrivals, odds as u32, const { LOTS }),
            self.arrivals - min(self.arrivals, elsewhere),
            min(self.arrivals, room),
        );
        let left = picked(draw, self.departures, stay, self.staying);
        self.arrivals -= came;
        self.departures -= left;
        self.staying -= stay;
        self.room = elsewhere;
        self.weight -= weight;
        stay + came - left
    }
}

#[value]
pub(crate) struct Muster {
    pub struck_firms: u32,
    pub struck_members: u32,
    pub agreed_firms: u32,
    beaten_firms: u32,
    outsiders: u32,
    contacts: u64,
    fears: u64,
    rumors: u64,
    asked: u32,
    wages: u64,
    strike_days: u32,
    agreement_days: u32,
    defeat_days: u32,
}

#[calculation]
impl Muster {
    pub fn none() -> Self {
        Muster {
            struck_firms: 0,
            struck_members: 0,
            agreed_firms: 0,
            beaten_firms: 0,
            outsiders: 0,
            contacts: 0,
            fears: 0,
            rumors: 0,
            asked: 0,
            wages: 0,
            strike_days: 0,
            agreement_days: 0,
            defeat_days: 0,
        }
    }

    pub fn count(&mut self, site: &Site, standing: &Standing) {
        let outsiders = site.staff - min(standing.members, site.staff);
        self.outsiders += outsiders;
        self.fears += (standing.fear as u64) * (site.firms as u64);
        self.rumors += (standing.notoriety as u64) * (site.firms as u64);
        self.contacts += (outsiders as u64) * (density(standing.members, site.staff) as u64);
        match standing.dispute {
            Dispute::STRIKE_WORD => {
                self.struck_firms += site.firms;
                self.struck_members += standing.members;
                self.asked = max(self.asked, standing.wage);
                self.strike_days = max(self.strike_days, standing.days);
            }
            Dispute::AGREEMENT_WORD => {
                self.agreed_firms += site.firms;
                self.wages += (standing.wage as u64) * (site.firms as u64);
                self.agreement_days = max(self.agreement_days, standing.days);
            }
            Dispute::DEFEAT_WORD => {
                self.beaten_firms += site.firms;
                self.defeat_days = max(self.defeat_days, standing.days);
            }
            _ => {}
        }
    }

    pub fn wage_floor(&self, wage: u32, firms: u32) -> u32 {
        let others = (firms - min(self.agreed_firms, firms)) as u64;
        quotient(self.wages + (wage as u64) * others, firms as u64) as u32
    }

    pub fn fear(&self, firms: u32) -> u32 {
        quotient(self.fears, firms as u64) as u32
    }

    pub fn notoriety(&self, firms: u32) -> u32 {
        quotient(self.rumors, firms as u64) as u32
    }

    pub fn asked(&self) -> u32 {
        self.asked
    }

    pub fn clustering(&self, members: u32, workforce: u32) -> u32 {
        let even = density(members, workforce);
        let met = quotient(self.contacts, max(self.outsiders, 1) as u64) as u32;
        select(self.outsiders > 0, even - min(met, even), 0)
    }

    pub fn beaten_firms(&self) -> u32 {
        self.beaten_firms
    }

    pub fn dispute(&self) -> Code<Dispute> {
        let settled = Code::<Dispute>::select(
            self.agreed_firms > 0,
            Code::<Dispute>::of(Dispute::Agreement),
            Code::<Dispute>::select(
                self.beaten_firms > 0,
                Code::<Dispute>::of(Dispute::Defeat),
                Code::<Dispute>::of(Dispute::Peace),
            ),
        );
        Code::<Dispute>::select(
            self.struck_firms > 0,
            Code::<Dispute>::of(Dispute::Strike),
            settled,
        )
    }

    pub fn days(&self) -> u32 {
        match self.dispute().bits() {
            Dispute::STRIKE_WORD => self.strike_days,
            Dispute::AGREEMENT_WORD => self.agreement_days,
            Dispute::DEFEAT_WORD => self.defeat_days,
            _ => 0u32,
        }
    }
}
