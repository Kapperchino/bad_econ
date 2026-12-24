use std::{sync::OnceLock, time::Instant};

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Moment(i64);

impl Moment {
    pub const fn at(nanoseconds: i64) -> Self {
        Self(nanoseconds)
    }

    pub fn now() -> Self {
        let epoch = epoch();
        Self(epoch.elapsed().as_nanos() as i64)
    }

    pub const fn nanoseconds(self) -> i64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    pub began: Moment,
    pub ended: Moment,
}

impl Span {
    pub const fn nanoseconds(self) -> i64 {
        self.ended.0 - self.began.0
    }

    pub fn overlap(self, other: Self) -> i64 {
        let began = self.began.max(other.began);
        let ended = self.ended.min(other.ended);
        (ended.0 - began.0).max(0)
    }

    pub fn joined(self, other: Self) -> Self {
        Self {
            began: self.began.min(other.began),
            ended: self.ended.max(other.ended),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceSpan {
    pub began: i64,
    pub ended: i64,
}

impl DeviceSpan {
    pub const fn on_host(self, ahead: i64) -> Span {
        Span {
            began: Moment(self.began + ahead),
            ended: Moment(self.ended + ahead),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    least: i64,
    most: i64,
}

impl Bounds {
    pub const UNKNOWN: Self = Self {
        least: i64::MIN,
        most: i64::MAX,
    };
    pub const EXACT: Self = Self { least: 0, most: 0 };

    pub const fn containing(host: Span, device: DeviceSpan) -> Self {
        Self {
            least: host.began.0 - device.began,
            most: host.ended.0 - device.ended,
        }
    }

    pub fn joined(self, other: Self) -> Self {
        Self {
            least: self.least.max(other.least),
            most: self.most.min(other.most),
        }
    }

    pub const fn ahead(self) -> i64 {
        self.least.midpoint(self.most)
    }

    pub const fn doubt(self) -> u64 {
        self.least.abs_diff(self.most) / 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AHEAD: i64 = 5_000;

    fn ran(committed: i64, began: i64, ended: i64, noticed: i64) -> Bounds {
        let host = Span {
            began: Moment(committed),
            ended: Moment(noticed),
        };
        let device = DeviceSpan {
            began: began - AHEAD,
            ended: ended - AHEAD,
        };
        Bounds::containing(host, device)
    }

    #[test]
    fn prompt_batches_pin_the_clock_that_slow_ones_leave_open() {
        let bounds = [
            ran(100, 900, 1_000, 1_020),
            ran(2_000, 2_010, 3_000, 3_700),
            ran(4_000, 4_400, 4_500, 4_900),
        ]
        .into_iter()
        .fold(Bounds::UNKNOWN, Bounds::joined);
        assert_eq!(bounds.ahead(), AHEAD + 5);
        assert_eq!(bounds.doubt(), 15);
    }

    #[test]
    fn a_device_span_lands_where_the_host_saw_it() {
        let span = DeviceSpan {
            began: 10,
            ended: 30,
        };
        let landed = span.on_host(AHEAD);
        assert_eq!(landed.began.nanoseconds(), 5_010);
        assert_eq!(landed.nanoseconds(), 20);
    }

    #[test]
    fn spans_that_miss_each_other_overlap_by_nothing() {
        let span = |began, ended| Span {
            began: Moment(began),
            ended: Moment(ended),
        };
        assert_eq!(span(0, 10).overlap(span(4, 30)), 6);
        assert_eq!(span(0, 10).overlap(span(20, 30)), 0);
    }
}
