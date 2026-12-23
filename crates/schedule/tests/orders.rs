use bad_econ_schedule::{Constant, Constants, Level, Levels, Span, Touch, Usage};

#[derive(Clone)]
enum Step {
    Launch(Vec<Touch>),
    Join,
}

fn conflicts(first: &Touch, second: &Touch) -> bool {
    first.span.overlaps(second.span)
        && match (&first.usage, &second.usage) {
            (Usage::Read, Usage::Read) => false,
            (Usage::Settle(early), Usage::Settle(late)) => {
                first.span != second.span || !early.agrees(late)
            }
            _ => true,
        }
}

fn conflict(first: &[Touch], second: &[Touch]) -> bool {
    first
        .iter()
        .any(|early| second.iter().any(|late| conflicts(early, late)))
}

fn assert_levels_order_every_conflict(steps: &[Step]) -> u32 {
    let mut levels = Levels::default();
    let mut placed = Vec::<(Vec<Touch>, Level)>::new();
    let mut total = 0;
    steps.iter().for_each(|step| match step {
        Step::Launch(touches) => {
            let level = levels.place(touches);
            placed.iter().for_each(|(early, at)| {
                assert!(!conflict(early, touches) || *at < level);
            });
            placed.push((touches.clone(), level));
        }
        Step::Join => {
            total += levels.depth();
            levels.clear();
            placed.clear();
        }
    });
    total + levels.depth()
}

struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % sides as u64) as usize
    }

    fn touch(&mut self) -> Touch {
        let start = self.roll(4) * 16;
        let span = Span {
            buffer: self.roll(3),
            start,
            end: start + (self.roll(3) + 1) * 16,
        };
        match self.roll(6) {
            0..=2 => Touch::read(span),
            3 => Touch::write(span),
            _ => Touch::settle(
                span,
                (0..self.roll(3))
                    .map(|_| Constant {
                        word: self.roll(4) as u32,
                        value: self.roll(2) as u32,
                    })
                    .collect(),
            ),
        }
    }

    fn step(&mut self) -> Step {
        let touches = (0..=self.roll(3)).map(|_| self.touch()).collect();
        match self.roll(20) {
            0 => Step::Join,
            _ => Step::Launch(touches),
        }
    }
}

fn recorded_day() -> Vec<Step> {
    include_str!("day.txt")
        .lines()
        .map(|line| match line {
            "join" => Step::Join,
            touches => Step::Launch(
                touches
                    .split(' ')
                    .map(|touch| {
                        let numbers = touch[1..]
                            .split(':')
                            .map(|number| number.parse().unwrap())
                            .collect::<Vec<usize>>();
                        let span = Span {
                            buffer: numbers[0],
                            start: numbers[1],
                            end: numbers[2],
                        };
                        match &touch[..1] {
                            "r" => Touch::read(span),
                            _ => Touch::write(span),
                        }
                    })
                    .collect(),
            ),
        })
        .collect()
}

#[test]
fn random_launches_keep_every_conflict_in_order() {
    (1..400).for_each(|seed| {
        let mut dice = Dice(seed * 7919);
        let steps = (0..60).map(|_| dice.step()).collect::<Vec<_>>();
        assert_levels_order_every_conflict(&steps);
    });
}

#[test]
fn a_recorded_day_keeps_every_conflict_in_order() {
    let day = recorded_day();
    let launches = day
        .iter()
        .filter(|step| matches!(step, Step::Launch(_)))
        .count();
    let levels = assert_levels_order_every_conflict(&day);
    assert!((levels as usize) < launches * 2 / 3);
}

#[test]
fn agreeing_constants_share_a_level_and_disagreeing_ones_do_not() {
    let span = Span {
        buffer: 0,
        start: 0,
        end: 64,
    };
    let settle = |word, value| {
        [Touch::settle(
            span,
            Constants::from_iter([Constant { word, value }]),
        )]
    };
    let mut levels = Levels::default();
    let first = levels.place(&settle(0, 1));
    assert_eq!(first, levels.place(&settle(1, 2)));
    assert_eq!(first, levels.place(&settle(0, 1)));
    let changed = levels.place(&settle(0, 3));
    assert!(changed > first);
    assert!(levels.place(&settle(1, 2)) > changed);
    let read = levels.place(&[Touch::read(span)]);
    assert!(read > changed);
    assert!(levels.place(&settle(1, 2)) > read);
}

#[test]
fn a_constant_outside_its_buffer_counts_as_a_write() {
    let span = Span {
        buffer: 0,
        start: 0,
        end: 8,
    };
    let outside = Touch::settle(span, Constants::from_iter([Constant { word: 2, value: 1 }]));
    assert_eq!(outside, Touch::write(span));
}
