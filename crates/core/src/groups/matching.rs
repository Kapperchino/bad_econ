use super::{Attribute, Tie};
use crate::{
    list::{List, Listed, Listing, Packed},
    operator::line_up,
    parameters,
    parameters::Parameters,
    play::Play,
    record,
    stream::FieldSpan,
    system,
    system::{Clock, RowId, SystemParam},
    table::TableName,
    tally::{Post, Tally},
};
use bad_econ_compute::{gpu::random::mix, parallel::group::key_bits, storage::codes::Code};
use bad_econ_words::codes::word_codes;
use cubecl::prelude::*;
use std::marker::PhantomData;

const FAMILY_ROWS: u32 = 16;
const PLACE_BITS: u32 = 12;
const RANK_BITS: u32 = 24;
const HIGHEST_RANK: u32 = (1 << RANK_BITS) - 1;

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Role {
        Apart = 0,
        Vacant = 1,
        Whole = 2,
        Parting = 3,
        Leaving = 4,
    }
}

#[cube]
pub trait Grouping: SystemParam + 'static {
    type Row: TableName;
    type Attribute: Attribute;

    fn role(groups: &Self, row: u32) -> Code<Role>;
    fn members(groups: &Self, row: u32) -> u32;
    fn compatible(groups: &Self, row: u32, other: u32) -> bool;
    fn place(groups: &Self, row: u32, turn: u32) -> f32;
    fn lot(_groups: &Self) -> u32 {
        0u32.runtime()
    }
    fn loss_floor(_groups: &Self, _row: u32, _other: u32) -> f32 {
        0.0f32.runtime()
    }
    fn loss(groups: &Self, row: u32, other: u32, lot: u32) -> f32;
    fn strain(groups: &Self, row: u32) -> f32;
    fn value(groups: &Self, row: u32, #[comptime] attribute: Self::Attribute) -> u32;
}

fn tied<A: Attribute>(tie: Tie) -> Vec<A> {
    A::ALL
        .iter()
        .copied()
        .filter(|attribute| attribute.tie() == tie)
        .collect()
}

#[cube]
pub fn alike<G: Grouping>(groups: &G, row: u32, other: u32, #[comptime] tie: Tie) -> bool {
    let mut alike = true;
    for attribute in comptime!(tied::<G::Attribute>(tie)) {
        alike = alike && G::value(groups, row, attribute) == G::value(groups, other, attribute);
    }
    alike
}

#[cube]
fn neighbourhood<G: Grouping>(groups: &G, row: u32, families: u32, turn: u32) -> u32 {
    let mut family = 0u32;
    for attribute in comptime!(tied::<G::Attribute>(Tie::Strict)) {
        family = mix(G::value(groups, row, attribute) ^ family);
    }
    let places = f32::cast_from(comptime!((1u32 << PLACE_BITS) - 1).runtime());
    let place = u32::cast_from(clamp(G::place(groups, row, turn), 0.0f32, 1.0f32) * places);
    ((family % families) << comptime!(PLACE_BITS)) | place
}

#[cube]
fn rank(amount: f32) -> u32 {
    u32::reinterpret(max(amount, 0.0f32)) >> comptime!(u32::BITS - 1 - RANK_BITS)
}

const ENTRANTS_SHARE: u32 = 2;

#[parameters]
pub struct Room {
    reserve: u32,
    families: u32,
    most: u32,
    rows: u32,
}

impl Room {
    pub fn new(reserve: u32) -> Self {
        Self {
            reserve,
            families: 1,
            most: u32::MAX,
            rows: 0,
        }
    }

    pub fn limited(self, most: u32, rows: usize) -> Self {
        Self {
            most,
            rows: rows as u32,
            ..self
        }
    }

    fn among(self, rows: usize) -> Self {
        Self {
            families: (rows as u32 / FAMILY_ROWS).clamp(1, 1 << (u32::BITS - PLACE_BITS)),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Regrouping {
    Never,
    Daily(Room),
}

#[record]
pub struct Seat {
    row: u32,
}

#[record]
pub struct Relative {
    neighbourhood: u32,
    row: u32,
    role: u32,
    members: u32,
}

#[record]
pub struct Pair {
    first: u32,
    second: u32,
    host: u32,
    lot: u32,
}

#[record]
pub struct Estimate {
    loss: u32,
}

#[record]
pub struct Contender {
    row: u32,
    limit: u32,
}

#[record]
pub struct Merger {
    host: u32,
    guest: u32,
    loss: u32,
}

#[record]
pub struct Strained {
    row: u32,
    ease: u32,
}

struct Vacancies<G>(PhantomData<G>);
struct Relatives<G>(PhantomData<G>);
struct Unmatched<G>(PhantomData<G>);
struct Adoptions<G>(PhantomData<G>);
struct Pairs<G>(PhantomData<G>);
struct Estimates<G>(PhantomData<G>);
struct Contenders<G>(PhantomData<G>);
struct Finalists<G>(PhantomData<G>);
struct Mergers<G>(PhantomData<G>);
struct Strains<G>(PhantomData<G>);

impl<G: Grouping> List for Vacancies<G> {
    type Row = Seat;
}

impl<G: Grouping> List for Relatives<G> {
    type Row = Relative;
}

impl<G: Grouping> List for Unmatched<G> {
    type Row = Seat;
}

impl<G: Grouping> List for Adoptions<G> {
    type Row = Merger;
}

impl<G: Grouping> List for Pairs<G> {
    type Row = Pair;
}

impl<G: Grouping> List for Estimates<G> {
    type Row = Estimate;
}

impl<G: Grouping> List for Contenders<G> {
    type Row = Contender;
}

impl<G: Grouping> List for Finalists<G> {
    type Row = Merger;
}

impl<G: Grouping> List for Mergers<G> {
    type Row = Merger;
}

impl<G: Grouping> List for Strains<G> {
    type Row = Strained;
}

pub struct Transfers<G>(PhantomData<G>);
pub struct Engagements<G>(PhantomData<G>);

impl<G: Grouping> Tally for Transfers<G> {
    type By = G::Row;
}

impl<G: Grouping> Tally for Engagements<G> {
    type By = G::Row;
}

#[system(over = G::Row)]
fn sort_groups<G: Grouping>(
    id: RowId,
    groups: G,
    room: Room,
    clock: Clock,
    mut vacancies: Listing<Vacancies<G>>,
    mut relatives: Listing<Relatives<G>>,
    mut strains: Listing<Strains<G>>,
) {
    let role = G::role(&groups, id.row);
    if role.is(Role::Vacant) {
        vacancies.list(Seat { row: id.row });
    }
    if role.is(Role::Whole) || role.is(Role::Parting) || role.is(Role::Leaving) {
        relatives.list(Relative {
            neighbourhood: neighbourhood::<G>(&groups, id.row, room.families, clock.day()),
            row: id.row,
            role: role.bits(),
            members: G::members(&groups, id.row),
        });
    }
    if role.is(Role::Whole) && !clock.day().is_multiple_of(2) {
        let strain = rank(G::strain(&groups, id.row));
        if strain > 0 {
            strains.list(Strained {
                row: id.row,
                ease: comptime!(HIGHEST_RANK) - strain,
            });
        }
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum Match {
        Strangers = 0,
        Merger = 1,
        Adoption = 2,
        Fostering = 3,
    }
}

#[cube]
fn suited(one: &Relative, other: &Relative) -> Code<Match> {
    let whole = Code::<Role>::load(one.role).is(Role::Whole);
    let parting = Code::<Role>::load(one.role).is(Role::Parting);
    let stays = Code::<Role>::load(other.role).is(Role::Whole);
    let joins = Code::<Role>::load(other.role).is(Role::Parting);
    let hosted = Code::<Match>::select(
        whole && joins,
        Code::<Match>::of(Match::Fostering),
        Code::<Match>::of(Match::Strangers),
    );
    let met = Code::<Match>::select(whole && stays, Code::<Match>::of(Match::Merger), hosted);
    Code::<Match>::select(parting && stays, Code::<Match>::of(Match::Adoption), met)
}

#[system(over = G::Row)]
fn match_relatives<G: Grouping>(
    id: RowId,
    groups: G,
    clock: Clock,
    relatives: Packed<Relatives<G>>,
    mut unmatched: Listing<Unmatched<G>>,
    mut adoptions: Listing<Adoptions<G>>,
    mut pairs: Listing<Pairs<G>>,
) {
    if id.row < relatives.count() {
        let first = (id.row + clock.day()).is_multiple_of(2);
        let partner = select(first, id.row + 1, max(id.row, 1) - 1);
        let paired = partner < relatives.count() && partner != id.row;
        let own = relatives.at(id.row);
        let other = relatives.at(select(paired, partner, id.row));
        let fits = other.members <= u32::MAX - own.members;
        let suitor = suited(&own, &other);
        let mut candidate = first && suitor.is(Match::Merger);
        if suitor.is(Match::Adoption) && clock.day().is_multiple_of(2) {
            candidate = alike::<G>(&groups, own.row, other.row, Tie::Loose);
        }
        let mut kin = false;
        if candidate && paired && fits {
            kin = alike::<G>(&groups, own.row, other.row, Tie::Strict);
        }
        let mut compatible = false;
        if kin {
            let hosts = suitor.is(Match::Merger) && own.members >= other.members;
            let host = select(hosts, own.row, other.row);
            let guest = select(hosts, other.row, own.row);
            compatible = G::compatible(&groups, host, guest);
        }
        if compatible && suitor.is(Match::Adoption) {
            adoptions.list(Merger {
                host: other.row,
                guest: own.row,
                loss: 0u32,
            });
        }
        if !compatible && !Code::<Role>::load(own.role).is(Role::Whole) {
            unmatched.list(Seat { row: own.row });
        }
        if compatible && suitor.is(Match::Merger) {
            pairs.list(Pair {
                first: own.row,
                second: other.row,
                lot: G::lot(&groups),
                host: select(own.members >= other.members, own.row, other.row),
            });
        }
    }
}

#[derive(CubeType)]
struct TransferPlan {
    seated: u32,
    merging: u32,
    dividing: u32,
    unused: u32,
}

#[cube]
impl TransferPlan {
    fn new(
        room: &Room,
        day: u32,
        vacant: u32,
        waiting: u32,
        pairs: u32,
        strains: u32,
    ) -> TransferPlan {
        let used = max(room.rows, vacant) - vacant;
        let ceiling = room.most - min(room.most, room.reserve / comptime!(ENTRANTS_SHARE));
        let headroom = ceiling - min(ceiling, used);
        let seated = min(min(vacant, waiting), headroom);
        let left = vacant - seated;
        let merging_day = day.is_multiple_of(2);
        let settled = room.most - min(room.most, room.reserve);
        let excess = max(used, settled) - settled;
        let merging = select(
            merging_day,
            min(pairs, max(max(room.reserve, left) - left, excess)),
            0,
        );
        let spare = min(left - min(left, room.reserve / 4), headroom - seated);
        let dividing = select(merging_day, 0, min(spare, strains));
        let unused = left - min(room.reserve, left);

        TransferPlan {
            seated,
            merging,
            dividing,
            unused,
        }
    }

    fn required(&self) -> u32 {
        self.merging + self.dividing - min(self.dividing, self.unused)
    }

    fn preview(&self, pairs: u32) -> u32 {
        let target = u64::cast_from(self.required()) * 5u64 / 2u64;
        u32::cast_from(min(target, u64::cast_from(pairs)))
    }
}

#[cube]
fn score<G: Grouping>(groups: &G, pair: &Pair) -> Merger {
    Merger {
        host: pair.host,
        guest: select(pair.host == pair.first, pair.second, pair.first),
        loss: rank(G::loss(groups, pair.first, pair.second, pair.lot)),
    }
}

#[system(over = G::Row)]
fn estimate_mergers<G: Grouping>(
    id: RowId,
    groups: G,
    pairs: Packed<Pairs<G>>,
    mut estimates: Listing<Estimates<G>>,
) {
    if id.row < pairs.count() {
        let pair = pairs.at(id.row);
        estimates.list(Estimate {
            loss: rank(G::loss_floor(&groups, pair.first, pair.second)),
        });
    }
}

#[system(over = G::Row)]
fn shortlist<G: Grouping>(
    id: RowId,
    estimates: Listed<Estimates<G>>,
    ordered: Packed<Estimates<G>>,
    room: Room,
    clock: Clock,
    vacancies: Packed<Vacancies<G>>,
    unmatched: Packed<Unmatched<G>>,
    strains: Packed<Strains<G>>,
    mut contenders: Listing<Contenders<G>>,
) {
    let plan = TransferPlan::new(
        &room,
        clock.day(),
        vacancies.count(),
        unmatched.count(),
        ordered.count(),
        strains.count(),
    );
    let preview = plan.preview(ordered.count());
    if preview > 0 && id.row < ordered.count() {
        let limit = ordered.at(preview - 1).loss;
        if estimates.at(id.row).loss <= limit {
            contenders.list(Contender { row: id.row, limit });
        }
    }
}

#[system(over = G::Row)]
fn rank_mergers<G: Grouping>(
    id: RowId,
    groups: G,
    pairs: Packed<Pairs<G>>,
    contenders: Packed<Contenders<G>>,
    mut finalists: Listing<Finalists<G>>,
) {
    if id.row < contenders.count() {
        let contender = contenders.at(id.row);
        let pair = pairs.at(contender.row);
        let merger = score::<G>(&groups, &pair);
        if contenders.count() == pairs.count() || merger.loss <= contender.limit {
            finalists.list(merger);
        }
    }
}

#[system(over = G::Row)]
fn choose_mergers<G: Grouping>(
    id: RowId,
    groups: G,
    pairs: Packed<Pairs<G>>,
    finalists: Packed<Finalists<G>>,
    room: Room,
    clock: Clock,
    vacancies: Packed<Vacancies<G>>,
    unmatched: Packed<Unmatched<G>>,
    strains: Packed<Strains<G>>,
    mut mergers: Listing<Mergers<G>>,
) {
    let plan = TransferPlan::new(
        &room,
        clock.day(),
        vacancies.count(),
        unmatched.count(),
        pairs.count(),
        strains.count(),
    );
    let complete = finalists.count() >= min(plan.required(), pairs.count());
    if complete && id.row < finalists.count() {
        mergers.list(finalists.at(id.row));
    }
    if !complete && id.row < pairs.count() {
        mergers.list(score::<G>(&groups, &pairs.at(id.row)));
    }
}

word_codes! {
    #[derive(Clone, Copy)]
    enum Errand {
        Rest = 0 => REST_WORD,
        Adopt = 1 => ADOPT_WORD,
        Seat = 2 => SEAT_WORD,
        Merge = 3 => MERGE_WORD,
        Divide = 4 => DIVIDE_WORD,
    }
}

#[system(over = G::Row)]
fn arrange_transfers<G: Grouping>(
    id: RowId,
    room: Room,
    clock: Clock,
    vacancies: Packed<Vacancies<G>>,
    unmatched: Packed<Unmatched<G>>,
    adoptions: Packed<Adoptions<G>>,
    mergers: Packed<Mergers<G>>,
    strains: Packed<Strains<G>>,
    mut transfers: Post<Transfers<G>>,
    mut engagements: Post<Engagements<G>>,
) {
    let adopted = adoptions.count();
    let plan = TransferPlan::new(
        &room,
        clock.day(),
        vacancies.count(),
        unmatched.count(),
        mergers.count(),
        strains.count(),
    );
    let seated = plan.seated;
    let unused = plan.unused;
    let merging = plan.merging;
    let dividing = plan.dividing;
    let seat = id.row - min(id.row, adopted);
    let place = seat - min(seat, seated);
    let mut worthwhile = place < min(dividing, unused);
    let purchase = place - min(place, unused);
    if place >= unused && place < dividing && purchase < mergers.count() {
        let gain = comptime!(HIGHEST_RANK) - strains.at(place).ease;
        worthwhile = gain > mergers.at(purchase).loss;
    }
    let divide = Code::<Errand>::select(
        worthwhile,
        Code::<Errand>::of(Errand::Divide),
        Code::<Errand>::of(Errand::Rest),
    );
    let merge = Code::<Errand>::select(place < merging, Code::<Errand>::of(Errand::Merge), divide);
    let settle = Code::<Errand>::select(seat < seated, Code::<Errand>::of(Errand::Seat), merge);
    let errand =
        Code::<Errand>::select(id.row < adopted, Code::<Errand>::of(Errand::Adopt), settle);
    match errand.bits() {
        Errand::ADOPT_WORD => {
            let adoption = adoptions.at(id.row);
            transfers.post(adoption.guest, 0u32, adoption.host + 1);
            engagements.post(adoption.host, 1u32, 0u32);
        }
        Errand::SEAT_WORD => {
            let start = mix(clock.day()) % max(unmatched.count(), 1);
            let group = unmatched.at((start + seat) % max(unmatched.count(), 1)).row;
            transfers.post(vacancies.at(seat).row, group + 1, 0u32);
            engagements.post(group, 1u32, 0u32);
        }
        Errand::DIVIDE_WORD => {
            let group = strains.at(place).row;
            transfers.post(vacancies.at(seated + place).row, group + 1, 0u32);
            engagements.post(group, 1u32, 0u32);
        }
        Errand::MERGE_WORD => {
            let merger = mergers.at(place);
            transfers.post(merger.guest, 0u32, merger.host + 1);
            engagements.post(merger.host, 1u32, 0u32);
        }
        _ => {}
    }
}

pub fn regroup<G: Grouping>(day: &Play<'_>, regrouping: Regrouping) {
    match regrouping {
        Regrouping::Never => {
            day.post_nothing::<Transfers<G>>()
                .post_nothing::<Engagements<G>>();
        }
        Regrouping::Daily(room) => arrange::<G>(day, room),
    }
}

fn arrange<G: Grouping>(day: &Play<'_>, room: Room) {
    let world = day.world();
    let room = room.among(world.table(G::Row::NAME).rows);
    day.lend::<Room>(move || room.launch())
        .run(sort_groups::<G>::default())
        .pack::<Vacancies<G>>();
    let relatives = line_up::<Relative>(
        &world.device,
        &day.list::<Relatives<G>>(),
        FieldSpan::of::<relative::neighbourhood>(),
        key_bits(room.families as usize - 1) + PLACE_BITS,
    );
    day.hand_over::<Packed<Relatives<G>>>(relatives)
        .run(match_relatives::<G>::default())
        .pack::<Unmatched<G>>()
        .pack::<Adoptions<G>>()
        .pack::<Pairs<G>>()
        .run(estimate_mergers::<G>::default());
    let estimates = line_up::<Estimate>(
        &world.device,
        &day.list::<Estimates<G>>(),
        FieldSpan::of::<estimate::loss>(),
        RANK_BITS,
    );
    let strains = line_up::<Strained>(
        &world.device,
        &day.list::<Strains<G>>(),
        FieldSpan::of::<strained::ease>(),
        RANK_BITS,
    );
    day.hand_over::<Packed<Strains<G>>>(strains)
        .hand_over::<Packed<Estimates<G>>>(estimates)
        .run(shortlist::<G>::default())
        .pack::<Contenders<G>>()
        .run(rank_mergers::<G>::default())
        .pack::<Finalists<G>>()
        .run(choose_mergers::<G>::default());
    let mergers = line_up::<Merger>(
        &world.device,
        &day.list::<Mergers<G>>(),
        FieldSpan::of::<merger::loss>(),
        RANK_BITS,
    );
    day.hand_over::<Packed<Mergers<G>>>(mergers)
        .run(arrange_transfers::<G>::default());
}
