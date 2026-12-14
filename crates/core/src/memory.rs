#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lifetime {
    pub first: usize,
    pub last: usize,
}

impl Lifetime {
    pub const UNUSED: Self = Self {
        first: usize::MAX,
        last: 0,
    };

    pub fn touched(self, at: usize) -> Self {
        Self {
            first: self.first.min(at),
            last: self.last.max(at),
        }
    }

    pub fn spanning(self, start: usize, end: usize) -> Self {
        let escapes = self.first <= end && self.last >= start && self.first != usize::MAX;
        match escapes {
            true => self.touched(start).touched(end),
            false => self,
        }
    }
}

struct SharedBuffer {
    words: usize,
    free_after: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub buffers: Vec<usize>,
    pub words: Vec<usize>,
}

pub fn place(lifetimes: &[Lifetime], sizes: &[usize]) -> Placement {
    let mut order = (0..lifetimes.len()).collect::<Vec<_>>();
    order.sort_by_key(|&stream| (lifetimes[stream].first, stream));
    let mut buffers = Vec::<SharedBuffer>::new();
    let mut placed = vec![0; lifetimes.len()];
    order.into_iter().for_each(|stream| {
        let lifetime = lifetimes[stream];
        let free = buffers
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.free_after < lifetime.first)
            .max_by_key(|(_, buffer)| buffer.words)
            .map(|(at, _)| at);
        let at = free.unwrap_or(buffers.len());
        match free {
            Some(at) => {
                buffers[at].words = buffers[at].words.max(sizes[stream]);
                buffers[at].free_after = lifetime.last;
            }
            None => buffers.push(SharedBuffer {
                words: sizes[stream],
                free_after: lifetime.last,
            }),
        }
        placed[stream] = at;
    });
    Placement {
        buffers: placed,
        words: buffers.into_iter().map(|buffer| buffer.words).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_share_memory_only_when_their_lifetimes_do_not_overlap() {
        let spans =
            [(0, 1), (1, 3), (3, 4), (4, 6), (5, 6)].map(|(first, last)| Lifetime { first, last });
        let placement = place(&spans, &[100, 80, 120, 90, 10]);
        spans.iter().enumerate().for_each(|(a, left)| {
            spans.iter().enumerate().skip(a + 1).for_each(|(b, right)| {
                let overlap = left.first <= right.last && right.first <= left.last;
                assert!(!overlap || placement.buffers[a] != placement.buffers[b]);
            })
        });
        assert_eq!(placement.words.len(), 2);
    }
}
