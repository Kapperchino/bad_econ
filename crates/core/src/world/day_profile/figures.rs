use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Milliseconds(pub i64);

impl fmt::Display for Milliseconds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let milliseconds = format!("{:.3}", self.0 as f64 / 1e6);
        formatter.pad(&milliseconds)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Count(pub u64);

impl fmt::Display for Count {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = self.0.to_string();
        let grouped = digits
            .char_indices()
            .flat_map(|(index, digit)| {
                let comma = index > 0 && (digits.len() - index).is_multiple_of(3);
                comma.then_some(',').into_iter().chain([digit])
            })
            .collect::<String>();
        formatter.pad(&grouped)
    }
}

pub(super) fn share(part: i64, whole: i64) -> f64 {
    part as f64 / whole.max(1) as f64 * 100.0
}

pub(super) fn plural(count: u64, noun: &str) -> String {
    match count {
        1 => format!("1 {noun}"),
        _ => format!("{} {noun}s", Count(count)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures_read_the_way_people_write_them() {
        assert_eq!(Count(7).to_string(), "7");
        assert_eq!(Count(1_234_567).to_string(), "1,234,567");
        assert_eq!(format!("{:>9}", Count(123_456)), "  123,456");
        assert_eq!(format!("{:>8}", Milliseconds(1_234_567)), "   1.235");
        assert_eq!(plural(1, "row"), "1 row");
        assert_eq!(plural(1_000, "row"), "1,000 rows");
    }
}
