use super::{Grid, Handle};
use bad_econ_schedule::{Span, Touch};
use bad_econ_shader::Access;
use objc2::rc::Retained;

pub(super) struct Bindings {
    slots: Box<[Option<usize>]>,
    touches: Box<[Touch]>,
    words: Box<[u32]>,
}

fn span(handle: &Handle) -> Span {
    let view = handle.metal().unwrap();
    Span {
        buffer: Retained::as_ptr(view.buffer) as usize,
        start: view.range.start as usize,
        end: view.range.end as usize,
    }
}

impl Bindings {
    pub fn new(access: &[Access], parameters: usize) -> Self {
        let empty = Span {
            buffer: 0,
            start: 0,
            end: 0,
        };
        let mut touches = Vec::with_capacity(access.len() + 1);
        let slots = access
            .iter()
            .map(|mode| {
                let slot = touches.len();
                match mode {
                    Access::Unused => None,
                    Access::Read => Some(Touch::read(empty)),
                    Access::Write | Access::ReadWrite => Some(Touch::write(empty)),
                }
                .map(|touch| {
                    touches.push(touch);
                    slot
                })
            })
            .collect();
        touches.push(Touch::read(empty));
        Self {
            slots,
            touches: touches.into_boxed_slice(),
            words: vec![0; access.len() + parameters].into_boxed_slice(),
        }
    }

    pub fn patch(&mut self, buffers: &[Handle], args: &[u32], grid: &Grid) -> &[Touch] {
        assert_eq!(buffers.len(), self.slots.len());
        let (sizes, parameters) = self.words.split_at_mut(buffers.len());
        parameters.copy_from_slice(args);
        for ((handle, slot), size) in buffers.iter().zip(&self.slots).zip(sizes) {
            let range = span(handle);
            *size = (range.end - range.start) as u32;
            if let Some(index) = slot {
                self.touches[*index].span = range;
            }
        }
        let indirect = self.touches.len() - 1;
        match grid {
            Grid::Static(..) => &self.touches[..indirect],
            Grid::Dynamic(counts) => {
                self.touches[indirect].span = span(counts);
                &self.touches
            }
        }
    }

    pub fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.words)
    }
}
