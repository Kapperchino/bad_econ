use crate::{configuration::EconomyConfig, tables::profile};
use bad_econ_core::index::Partition;
use bad_econ_domain::{Position, ScenarioConfig};
use cubecl::prelude::*;

pub const QUERY_GRID: u32 = 128;
const PATCH: u32 = 16;
const GROUND_SIDE: u32 = 1024;

pub type FirmsByCell = Partition<profile::trade_cell>;
pub type FirmsByPatch = Partition<profile::patch>;
pub type ActorsByLand = Partition<profile::land_cell>;

#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpatialGrid {
    pub side: u32,
    pub tile: u32,
}

impl SpatialGrid {
    pub fn market(config: &ScenarioConfig) -> Self {
        Self {
            side: config.map_size.div_ceil(config.search_radius),
            tile: config.search_radius,
        }
    }

    pub fn query(config: &ScenarioConfig) -> Self {
        let tile = config.map_size.div_ceil(QUERY_GRID);
        Self {
            side: config.map_size.div_ceil(tile),
            tile,
        }
    }

    pub fn patches(map_size: u32) -> Self {
        let tile = map_size.div_ceil(GROUND_SIDE).max(PATCH);
        Self {
            side: map_size.div_ceil(tile),
            tile,
        }
    }

    pub fn cells(self) -> u32 {
        self.side * self.side
    }

    pub fn cell(self, position: Position) -> u32 {
        position.y / self.tile * self.side + position.x / self.tile
    }
}

#[cube]
impl SpatialGrid {
    pub fn trading(config: &EconomyConfig) -> SpatialGrid {
        SpatialGrid {
            side: config.spatial_side,
            tile: config.search_radius,
        }
    }

    pub fn cell_at(&self, x: u32, y: u32) -> u32 {
        y / self.tile * self.side + x / self.tile
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use bad_econ_core::{system, table, testing::run_cases};

    #[table]
    pub struct Placement {
        side: u32,
        tile: u32,
        x: u32,
        y: u32,
        cell: u32,
    }

    #[system(over = Placement)]
    fn place(mut placement: PlacementRow) {
        let grid = SpatialGrid {
            side: placement.side(),
            tile: placement.tile(),
        };
        let cell = grid.cell_at(placement.x(), placement.y());
        placement.set_cell(cell);
    }

    #[test]
    fn kernel_cells_match_their_host_twins_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let cases = [
            [1, 1, 0, 0],
            [1, 4096, 4095, 17],
            [8, 125, 999, 1],
            [16, 64, 1023, 1023],
            [128, 8, 1023, 512],
        ];
        let placed = run_cases::<Placement, _>(
            &device,
            cases,
            |placements, row, [side, tile, x, y]| {
                placements.set_side(row, side);
                placements.set_tile(row, tile);
                placements.set_x(row, x);
                placements.set_y(row, y);
            },
            place,
        )?;
        for (row, [side, tile, x, y]) in cases.into_iter().enumerate() {
            let grid = SpatialGrid { side, tile };
            assert_eq!(placed.cell(row), grid.cell(Position { x, y }));
        }
        Ok(())
    }
}
