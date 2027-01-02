use cubecl::{client::Client, server::Handle};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    U32,
    F32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    dimensions: Box<[usize]>,
    elements: usize,
}

impl Shape {
    pub fn new(dimensions: impl Into<Box<[usize]>>) -> Self {
        let dimensions = dimensions.into();
        let elements = dimensions
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .expect("GPU buffer shape overflow");
        Self {
            dimensions,
            elements,
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.dimensions
    }

    pub fn num_elements(&self) -> usize {
        self.elements
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(dimensions: [usize; N]) -> Self {
        Self::new(dimensions)
    }
}

#[derive(Clone)]
pub struct GpuBuffer {
    pub client: Client,
    pub handle: Handle,
    pub meta: Shape,
    pub dtype: DType,
}

impl GpuBuffer {
    pub(super) fn new_contiguous(
        client: Client,
        meta: Shape,
        handle: Handle,
        dtype: DType,
    ) -> Self {
        assert!(
            meta.num_elements() as u64 <= handle.size_in_used() / 4,
            "GPU buffer shape exceeds allocation"
        );
        Self {
            client,
            meta,
            handle,
            dtype,
        }
    }

    pub fn elem_size(&self) -> usize {
        match self.dtype {
            DType::U32 => size_of::<u32>(),
            DType::F32 => size_of::<f32>(),
        }
    }
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("shape", &self.meta)
            .field("dtype", &self.dtype)
            .field("handle", &self.handle)
            .finish()
    }
}
