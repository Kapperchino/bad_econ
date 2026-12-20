use anyhow::Result;
use bad_econ_core::prelude::*;
use std::time::Instant;

pub struct Step;
pub struct Litter;

impl Purpose for Step {
    const NAME: &'static str = "step";
}

impl Purpose for Litter {
    const NAME: &'static str = "litter";
}

#[table]
pub struct Patch {
    grass: f32,
    grazers: u32,
}

#[table(spare_percent = 50)]
pub struct Sheep {
    #[sight(1.5)]
    position: Vec2,
    energy: f32,
    hunter: Option<Ref<Wolf>>,
}

#[table(spare_percent = 50)]
pub struct Wolf {
    position: Vec2,
    energy: f32,
    prey: Option<Ref<Sheep>>,
}

#[record]
pub struct Lamb {
    mother: Ref<Sheep>,
}

#[record]
pub struct Cub {
    mother: Ref<Wolf>,
}

#[parameters]
pub struct Nature {
    side: f32,
    regrowth: f32,
    bite: f32,
    sheep_hunger: f32,
    wolf_hunger: f32,
    meal: f32,
    sheep_litter: f32,
    wolf_litter: f32,
}

#[system(over = Patch)]
fn regrow(mut patch: PatchRow, nature: Nature) {
    patch.set_grass(min(patch.grass() + nature.regrowth, 1.0));
    patch.set_grazers(0);
}

#[system(over = Sheep)]
fn roam(mut sheep: SheepRow, draw: Draw<Step>, nature: Nature) {
    let step = Vec2::new(draw.unit(0) - 0.5, draw.unit(1) - 0.5);
    sheep.set_position((sheep.position() + step).wrapped(nature.side));
}

#[cube]
fn under(patches: &Patchs, position: Vec2) -> Ref<Patch> {
    patches.cell(u32::cast_from(position.x), u32::cast_from(position.y))
}

#[system(over = Sheep)]
fn arrive(sheep: SheepRow, patches: Patchs, mut grazers: Give<patch::grazers>) {
    grazers.give(under(&patches, sheep.position()), 1);
}

#[system(over = Sheep)]
fn graze(mut sheep: SheepRow, patches: Patchs, mut grass: Give<patch::grass>, nature: Nature) {
    let here = under(&patches, sheep.position());
    let patch = patches.at(here);
    let share = min(patch.grass() / f32::cast_from(patch.grazers()), nature.bite);
    grass.give(here, -share);
    sheep.add_energy(share - nature.sheep_hunger);
}

#[system(over = Wolf)]
fn stalk(
    mut wolf: WolfRow,
    near: Near<sheep::position>,
    draw: Draw<Step>,
    mut hunter: Claim<sheep::hunter>,
    nature: Nature,
) {
    let mut closest = 1000.0f32;
    let mut prey = Link::<Sheep>::none();
    let mut step = Vec2::new(draw.unit(0) - 0.5, draw.unit(1) - 0.5);
    for other in near.within(wolf.position(), 1.5) {
        if other.distance_squared < closest {
            closest = other.distance_squared;
            prey = Link::<Sheep>::some(other.id);
            step = other.offset;
        }
    }
    if prey.is_some() {
        hunter.claim(prey.target());
    }
    wolf.set_prey(prey);
    wolf.set_position((wolf.position() + step).wrapped(nature.side));
}

#[system(over = Wolf)]
fn feast(mut wolf: WolfRow, flock: Sheeps, nature: Nature) {
    let prey = wolf.prey();
    wolf.sub_energy(nature.wolf_hunger);
    if prey.is_some() {
        let hunter = flock.at(prey.target()).hunter();
        if hunter.is_some() && hunter.target().row() == wolf.id().row() {
            wolf.add_energy(nature.meal);
        }
    }
    wolf.set_prey(Link::<Sheep>::none());
}

#[system(over = Sheep)]
fn fall(sheep: SheepRow, mut gone: Emit<Despawn<Sheep>>) {
    if sheep.hunter().is_some() || sheep.energy() <= 0.0 {
        gone.emit(Despawn::<Sheep>::new(sheep.id()));
    }
}

#[system(over = Wolf)]
fn starve(wolf: WolfRow, mut gone: Emit<Despawn<Wolf>>) {
    if wolf.energy() <= 0.0 {
        gone.emit(Despawn::<Wolf>::new(wolf.id()));
    }
}

#[system(over = Sheep)]
fn breed_sheep(mut sheep: SheepRow, draw: Draw<Litter>, nature: Nature, mut lambs: Emit<Lamb>) {
    if draw.unit(0) < nature.sheep_litter * sheep.energy() {
        sheep.set_energy(sheep.energy() * 0.5);
        lambs.emit(Lamb { mother: sheep.id() });
    }
}

#[system(over = Stream<Lamb>)]
fn raise_lamb(lamb: Lamb, mut child: SheepRow, flock: Sheeps) {
    let mother = flock.at(lamb.mother);
    child.set_position(mother.position());
    child.set_energy(mother.energy());
}

#[system(over = Wolf)]
fn breed_wolves(mut wolf: WolfRow, draw: Draw<Litter>, nature: Nature, mut cubs: Emit<Cub>) {
    if draw.unit(0) < nature.wolf_litter * wolf.energy() {
        wolf.set_energy(wolf.energy() * 0.5);
        cubs.emit(Cub { mother: wolf.id() });
    }
}

#[system(over = Stream<Cub>)]
fn raise_cub(cub: Cub, mut child: WolfRow, pack: Wolfs) {
    let mother = pack.at(cub.mother);
    child.set_position(mother.position());
    child.set_energy(mother.energy());
}

fn scattered(row: usize, salt: u32) -> f32 {
    let mixed = (row as u32 ^ salt.rotate_left(16)).wrapping_mul(0x9e37_79b1);
    ((mixed ^ mixed >> 15).wrapping_mul(0x85eb_ca77) >> 8) as f32 / (1 << 24) as f32
}

fn main() -> Result<()> {
    let side = std::env::args()
        .nth(1)
        .map_or(Ok(1000), |side| side.parse::<usize>())?;
    let patches = side * side;
    let place = move |row: usize, salt: u32| Vec2 {
        x: scattered(row, salt) * side as f32,
        y: scattered(row, salt + 1) * side as f32,
    };
    let mut builder = WorldBuilder::default();
    builder
        .parameters(Nature {
            side: side as f32,
            regrowth: 0.03,
            bite: 0.2,
            sheep_hunger: 0.05,
            wolf_hunger: 0.1,
            meal: 0.6,
            sheep_litter: 0.04,
            wolf_litter: 0.1,
        })
        .lattice::<Patch>(LatticeShape::new(side, side), |patches, row| {
            patches.set_grass(row, scattered(row, 1));
        })
        .populate::<Sheep>(patches / 2, move |sheep, row| {
            sheep.set_position(row, place(row, 2));
            sheep.set_energy(row, 1.0);
        })
        .populate::<Wolf>(patches / 40, move |wolves, row| {
            wolves.set_position(row, place(row, 4));
            wolves.set_energy(row, 1.0);
        })
        .step(regrow)
        .step(roam)
        .step(arrive)
        .step(graze)
        .step(stalk)
        .step(feast)
        .despawn::<Sheep>(fall)
        .despawn::<Wolf>(starve)
        .spawn::<Sheep, _, _>(breed_sheep, raise_lamb)
        .spawn::<Wolf, _, _>(breed_wolves, raise_cub);
    let mut world = builder.open(7)?;
    world.run(1)?;
    let started = Instant::now();
    (0..15).try_for_each(|_| {
        world.run(20)?;
        println!(
            "day {:>3}: {:>8} sheep, {:>8} wolves",
            world.moment.day,
            world.rows::<Sheep>(),
            world.rows::<Wolf>(),
        );
        Ok::<_, anyhow::Error>(())
    })?;
    println!(
        "{patches} patches: {:.1} days/s",
        300.0 / started.elapsed().as_secs_f64()
    );
    Ok(())
}
