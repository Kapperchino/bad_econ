use bad_econ_compute::{
    Device,
    gpu::tensor,
    parallel::columns::{ColumnCopy, ColumnRun, Columns, Places, WordPatch, patch_words},
};
use bad_econ_domain::{ActorRows, Scenario};
use bad_econ_economy::layout::ActorLayout;
use burn_wgpu::CubeTensor;

const PROFILE: ColumnRun = ColumnRun {
    source: 0,
    target: 0,
    width: 1,
    columns: ActorLayout::WORDS as u32,
};

#[derive(Clone, Copy)]
pub(crate) struct ActorProfiles<'a> {
    pub device: &'a Device,
    pub scenario: &'a Scenario,
    pub words: &'a CubeTensor,
}

impl ActorProfiles<'_> {
    fn stride(&self) -> usize {
        self.words.meta.num_elements() / ActorLayout::WORDS
    }

    pub fn patches(&self, actors: &ActorRows, rows: impl Iterator<Item = usize>) -> Vec<WordPatch> {
        self.patches_over(actors, rows, self.stride())
    }

    fn patches_over(
        &self,
        actors: &ActorRows,
        rows: impl Iterator<Item = usize>,
        stride: usize,
    ) -> Vec<WordPatch> {
        rows.flat_map(|row| {
            bytemuck::cast::<_, [u32; ActorLayout::WORDS]>(ActorLayout::new(
                self.scenario,
                actors,
                row,
            ))
            .into_iter()
            .enumerate()
            .map(move |(column, value)| WordPatch {
                at: (column * stride + row) as u32,
                value,
            })
        })
        .collect()
    }

    pub fn patched(&self, patches: &[WordPatch]) -> CubeTensor {
        let patched = self.device.empty(self.words.meta.num_elements());
        tensor::copy(self.device, self.words, &patched);
        patch_words(self.device, &patched, patches);
        patched
    }

    pub fn extended(&self, actors: &ActorRows) -> CubeTensor {
        let held = self.stride();
        let extended = self.device.empty(actors.len() * ActorLayout::WORDS);
        ColumnCopy {
            source: Columns {
                words: self.words,
                base: 0,
                stride: held,
            },
            target: Columns {
                words: &extended,
                base: 0,
                stride: actors.len(),
            },
            runs: [PROFILE].into(),
            rows: held,
            places: Places::After(0),
        }
        .run(self.device);
        let patches = self.patches_over(actors, held..actors.len(), actors.len());
        patch_words(self.device, &extended, &patches);
        extended
    }
}
