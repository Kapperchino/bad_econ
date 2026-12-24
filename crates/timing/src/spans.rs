use crate::Span;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spans(Vec<Span>);

impl Spans {
    pub fn covering(spans: impl IntoIterator<Item = Span>) -> Self {
        Self::bridging(spans, 0)
    }

    pub fn bridging(spans: impl IntoIterator<Item = Span>, slack: i64) -> Self {
        let mut spans = spans.into_iter().collect::<Vec<_>>();
        spans.sort();
        Self(spans.into_iter().fold(Vec::new(), |mut joined, span| {
            match joined.last_mut() {
                Some(last) if span.began.nanoseconds() <= last.ended.nanoseconds() + slack => {
                    *last = last.joined(span);
                }
                _ => joined.push(span),
            }
            joined
        }))
    }

    pub fn iter(&self) -> impl Iterator<Item = Span> {
        self.0.iter().copied()
    }

    pub fn nanoseconds(&self) -> i64 {
        self.iter().map(Span::nanoseconds).sum()
    }

    fn touching(&self, span: Span) -> &[Span] {
        let first = self.0.partition_point(|held| held.ended <= span.began);
        let past = self.0.partition_point(|held| held.began < span.ended);
        &self.0[first..past.max(first)]
    }

    pub fn overlap(&self, span: Span) -> i64 {
        self.touching(span)
            .iter()
            .map(|held| held.overlap(span))
            .sum()
    }

    pub fn common(&self, other: &Self) -> i64 {
        self.iter().map(|span| other.overlap(span)).sum()
    }

    pub fn gaps(&self, whole: Span) -> Self {
        let held = self.touching(whole);
        let opened = std::iter::once(whole.began).chain(held.iter().map(|span| span.ended));
        let closed = held.iter().map(|span| span.began).chain([whole.ended]);
        Self(
            opened
                .zip(closed)
                .map(|(began, ended)| Span { began, ended })
                .filter(|gap| gap.nanoseconds() > 0)
                .collect(),
        )
    }

    pub fn without(&self, other: &Self) -> Self {
        Self(self.iter().flat_map(|span| other.gaps(span).0).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Moment;

    fn span(began: i64, ended: i64) -> Span {
        Span {
            began: Moment::at(began),
            ended: Moment::at(ended),
        }
    }

    #[test]
    fn overlapping_spans_count_once() {
        let spans = Spans::covering([span(20, 30), span(0, 10), span(5, 12), span(12, 15)]);
        assert_eq!(spans, Spans(vec![span(0, 15), span(20, 30)]));
        assert_eq!(spans.nanoseconds(), 25);
        assert_eq!(spans.overlap(span(10, 25)), 10);
        assert_eq!(spans.overlap(span(15, 20)), 0);
    }

    #[test]
    fn short_pauses_are_bridged() {
        let spans = [span(0, 10), span(12, 20), span(30, 40)];
        assert_eq!(
            Spans::bridging(spans, 2),
            Spans(vec![span(0, 20), span(30, 40)])
        );
    }

    #[test]
    fn gaps_and_spans_fill_the_whole() {
        let spans = Spans::covering([span(-5, 3), span(10, 20), span(40, 60)]);
        let whole = span(0, 50);
        let gaps = spans.gaps(whole);
        assert_eq!(gaps, Spans(vec![span(3, 10), span(20, 40)]));
        assert_eq!(
            gaps.nanoseconds() + spans.overlap(whole),
            whole.nanoseconds()
        );
        assert_eq!(Spans::default().gaps(whole), Spans(vec![whole]));
    }

    #[test]
    fn taking_spans_away_leaves_the_rest() {
        let spans = Spans::covering([span(0, 10), span(20, 30)]);
        let taken = Spans::covering([span(5, 22), span(25, 26)]);
        let left = spans.without(&taken);
        assert_eq!(left, Spans(vec![span(0, 5), span(22, 25), span(26, 30)]));
        assert_eq!(left.common(&taken), 0);
        assert_eq!(
            left.nanoseconds() + spans.common(&taken),
            spans.nanoseconds()
        );
    }
}
