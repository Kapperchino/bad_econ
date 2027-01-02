use super::{Gpu, Handle, MetalBuffer, allocate};
use crate::runtime::{MemoryUsage, Storage};
use objc2_metal::MTLBuffer;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

const MAX_PAGES: usize = 128;
const CACHE_BYTES: u64 = 32 * 1024 * 1024;
const CHUNK_BYTES: usize = 64 * 1024;
const ALIGNMENT: usize = 256;

#[derive(Default)]
pub(super) struct Pool {
    pages: Vec<Handle>,
    cached: u64,
    total: Arc<AtomicU64>,
}

impl Pool {
    pub fn take(&mut self, gpu: &Gpu, size: usize) -> Handle {
        let bytes = size.max(4) as u64;
        let capacity = match bytes {
            ..=CACHE_BYTES => bytes.next_power_of_two(),
            _ => bytes,
        };
        match self
            .pages
            .iter()
            .find(|page| page.size() == capacity && page.can_mut())
        {
            Some(page) => page.clone(),
            None => {
                let buffer = Storage::Metal(allocate(gpu, capacity));
                let page = Handle::new(buffer, capacity, self.total.clone());
                if self.pages.len() < MAX_PAGES && self.cached + capacity <= CACHE_BYTES {
                    self.cached += capacity;
                    self.pages.push(page.clone());
                }
                page
            }
        }
    }

    pub fn usage(&self) -> MemoryUsage {
        let reserved_bytes = self.total.load(Ordering::Relaxed);
        let idle = self
            .pages
            .iter()
            .filter(|page| page.can_mut())
            .map(Handle::size)
            .sum::<u64>();
        MemoryUsage {
            reserved_bytes,
            in_use_bytes: reserved_bytes - idle,
        }
    }

    pub fn clear(&mut self) {
        self.pages.clear();
        self.cached = 0;
    }
}

pub(super) struct Slice<'a> {
    pub buffer: &'a MetalBuffer,
    pub offset: usize,
}

#[derive(Default)]
pub(super) struct Staging {
    pages: Vec<Handle>,
    next: usize,
}

impl Staging {
    pub fn hold_snapshot(&mut self, page: Handle) {
        self.next = page.size() as usize;
        self.pages.push(page);
    }

    pub fn put(&mut self, gpu: &Gpu, pool: &mut Pool, bytes: &[u8]) -> Slice<'_> {
        let end = self.next + bytes.len();
        if self
            .pages
            .last()
            .is_none_or(|page| page.size() < end as u64)
        {
            self.pages
                .push(pool.take(gpu, bytes.len().max(CHUNK_BYTES)));
            self.next = 0;
        }
        let offset = self.next;
        let buffer = self.pages.last().unwrap().metal().unwrap().buffer;
        self.next = (offset + bytes.len()).next_multiple_of(ALIGNMENT);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buffer.contents().cast::<u8>().as_ptr().add(offset),
                bytes.len(),
            );
        }
        Slice { buffer, offset }
    }
}
