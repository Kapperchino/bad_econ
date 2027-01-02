use crate::runtime::{Client, Handle};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub(super) const SHELVED_BYTES: usize = 32 * 1024 * 1024;
const LOOSEST_FIT: usize = 2;
const SIZE_STEPS: usize = 16;
const IDLE_SWEEPS: usize = 16;

struct Shelved {
    buffer: Handle,
    unused_sweeps: usize,
}

impl Shelved {
    fn finished(&self) -> bool {
        self.buffer.can_mut()
    }

    fn fits(&self, bytes: usize) -> bool {
        let sizes = bytes as u64..=(LOOSEST_FIT * bytes) as u64;
        self.finished() && sizes.contains(&self.buffer.size())
    }

    fn idle(&self) -> bool {
        self.finished() && self.unused_sweeps >= IDLE_SWEEPS
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sweep {
    Nothing,
    Removed,
}

fn roomy(bytes: usize) -> usize {
    bytes.next_multiple_of(bytes.next_power_of_two().div_ceil(SIZE_STEPS))
}

#[derive(Clone, Default)]
pub(super) struct Shelf {
    buffers: Arc<Mutex<Vec<Shelved>>>,
}

impl Shelf {
    pub fn take(&self, client: &Client, bytes: usize) -> Handle {
        let mut buffers = self.buffers();
        let snuggest = (0..buffers.len())
            .filter(|&place| buffers[place].fits(bytes))
            .min_by_key(|&place| buffers[place].buffer.size());
        let buffer = match snuggest {
            Some(place) => buffers.swap_remove(place).buffer.recycled(),
            None => client.empty(roomy(bytes)),
        };
        let capacity = buffer.size() as usize;
        buffers.push(Shelved {
            buffer: buffer.clone(),
            unused_sweeps: 0,
        });
        buffer.offset_end((capacity - bytes) as u64)
    }

    pub fn idle_bytes(&self) -> u64 {
        self.buffers()
            .iter()
            .filter(|entry| entry.finished())
            .map(|entry| entry.buffer.size())
            .sum()
    }

    pub fn sweep(&self) -> Sweep {
        let mut buffers = self.buffers();
        let before = buffers.len();
        buffers.retain(|shelved| !shelved.idle());
        buffers
            .iter_mut()
            .for_each(|shelved| shelved.unused_sweeps += 1);
        match before - buffers.len() {
            0 => Sweep::Nothing,
            _ => Sweep::Removed,
        }
    }

    pub fn clear(&self) {
        self.buffers().clear();
    }

    fn buffers(&self) -> MutexGuard<'_, Vec<Shelved>> {
        self.buffers.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, storage::layout::WORD_BYTES, system::AsBufferArg};
    use anyhow::Result;

    const WORDS: usize = SHELVED_BYTES / WORD_BYTES;

    fn shelved(device: &Device) -> Vec<u64> {
        let buffers = device.shelf.buffers();
        let sizes = buffers.iter().map(|shelved| shelved.buffer.size());
        let mut sizes = sizes.collect::<Vec<_>>();
        sizes.sort_unstable();
        sizes
    }

    fn bytes(words: usize) -> u64 {
        (words * WORD_BYTES) as u64
    }

    #[test]
    fn finished_buffers_serve_later_requests_under_a_new_identity_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        let held = device.empty(WORDS);
        let finished = device.empty(2 * WORDS);
        let identity = finished.handle.id;
        device.sync()?;
        let reserved = device.memory_usage().reserved_bytes;
        drop(finished);
        assert_eq!(
            device.memory_usage().in_use_bytes,
            reserved - bytes(2 * WORDS)
        );
        let next = device.empty(WORDS + 5);
        device.write(&held, &vec![7; WORDS]);
        device.write(&next, &vec![9; WORDS + 5]);
        assert_eq!(device.read(&held)?, vec![7; WORDS]);
        assert_eq!(device.read(&next)?, vec![9; WORDS + 5]);
        assert_eq!(shelved(&device), [bytes(WORDS), bytes(2 * WORDS)]);
        assert_ne!(next.handle.id, identity);
        assert!(device.memory_usage().reserved_bytes < reserved + bytes(WORDS));
        Ok(())
    }

    #[test]
    fn buffers_named_by_a_launch_that_has_not_started_are_not_reused_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        let named = device.empty(WORDS);
        let argument = named.buffer_arg();
        drop(named);
        let next = device.empty(WORDS);
        assert_eq!(shelved(&device), [bytes(WORDS); 2]);
        drop((argument, next));
        Ok(())
    }

    #[test]
    fn a_small_request_leaves_a_far_larger_buffer_alone_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        drop(device.empty(3 * WORDS));
        drop(device.empty(WORDS));
        assert_eq!(shelved(&device), [bytes(WORDS), bytes(3 * WORDS)]);
        Ok(())
    }

    #[test]
    fn a_request_that_grows_a_little_reuses_its_buffer_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        drop(device.empty(3 * WORDS + 5));
        device.sync()?;
        drop(device.empty(3 * WORDS + WORDS / 8));
        assert_eq!(shelved(&device), [bytes(3 * WORDS + WORDS / 4)]);
        Ok(())
    }

    #[test]
    fn only_finished_buffers_idle_for_many_sweeps_are_returned_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        let held = device.empty(WORDS);
        drop(device.empty(2 * WORDS));
        device.sync()?;
        let reserved = device.memory_usage().reserved_bytes;
        (0..IDLE_SWEEPS).try_for_each(|_| device.return_idle_memory())?;
        assert_eq!(shelved(&device), [bytes(WORDS), bytes(2 * WORDS)]);
        device.return_idle_memory()?;
        assert_eq!(shelved(&device), [bytes(WORDS)]);
        assert!(device.memory_usage().reserved_bytes + bytes(2 * WORDS) <= reserved);
        drop(held);
        Ok(())
    }

    #[test]
    fn a_buffer_held_for_long_is_returned_once_nobody_needs_it_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        let held = device.empty(WORDS);
        (0..=IDLE_SWEEPS).try_for_each(|_| device.return_idle_memory())?;
        assert_eq!(shelved(&device), [bytes(WORDS)]);
        drop(held);
        device.sync()?;
        device.return_idle_memory()?;
        assert!(shelved(&device).is_empty());
        Ok(())
    }

    #[test]
    fn a_cleared_shelf_returns_its_memory_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        drop(device.empty(3 * WORDS));
        device.sync()?;
        let before = device.memory_usage().reserved_bytes;
        device.release_memory()?;
        assert!(shelved(&device).is_empty());
        assert!(device.memory_usage().reserved_bytes + bytes(3 * WORDS) <= before);
        Ok(())
    }
}
