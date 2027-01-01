use super::{Result, model};

#[model]
mod tournament {
    pub struct Club {
        pub multiplier: u32,
    }

    pub struct Player {
        pub club: Ref<Club>,
        pub score: u32,
    }

    #[derive(Default, Debug, PartialEq)]
    pub struct Board {
        pub top: u32,
        pub runner_up: u32,
        pub last: u32,
        pub selected: u32,
        pub first: u32,
        pub team: u32,
        pub count: u64,
        pub found: bool,
        pub eligible: bool,
        pub combined: u32,
        pub peak: u32,
        pub order: u32,
        pub small: u32,
        pub large: u64,
    }

    impl Board {
        fn score(&mut self, players: &[Player], clubs: &[Club]) {
            let winners = players.iter().top_k_by(|player| player.score, 3);
            let finalists = players
                .iter()
                .filter(|p| p.score > 0)
                .sorted_by(|p| p.score, 4);
            let teams = players.iter().distinct_by(|p| p.club.row(), 3);
            let tally = players.iter().partition(|p| p.score > 0).count();
            let eligible = players
                .iter()
                .group_by(|p| p.club.row(), 3)
                .all(|p| p.score > 0);
            let best = players
                .iter()
                .join(clubs.iter(), |p| p.club)
                .max_by(|(player, club)| player.score % 13 + club.multiplier + 100 * club.index());
            self.top = winners.at(0).index;
            self.runner_up = winners.at(1).index;
            self.last = finalists.at(0).index;
            self.selected = finalists.count();
            self.first = teams.at(1).index;
            self.team = best.index;
            self.count = tally.at(0);
            self.eligible = eligible.at(2) && !eligible.at(1);
        }

        fn in_order(&mut self, players: &[Player]) {
            let mut order = 0u32;
            for player in players {
                if player.score > 0 {
                    order = order * 100 + player.index();
                }
            }
            self.order = order;
        }

        fn local_sum(&self, n: u32) -> u32 {
            let mut sum = 0u32;
            for i in 0u32..n {
                sum += i;
            }
            sum
        }

        fn small(&mut self) {
            let mut small = 0u32;
            for i in 0u32..4u32 {
                small += i;
            }
            self.small = self.local_sum(small);
        }

        fn large(&mut self) {
            let mut total: u64 = 0;
            for i in 0u32..5000u32 {
                if i % 2 == 0 {
                    total += i as u64;
                }
            }
            self.large = total;
        }

        fn summarize(&mut self, players: &[Player]) {
            let mut combined = 0u32;
            for player in players {
                if player.score > 0 {
                    combined += player.score;
                }
            }
            let mut peak = 0u32;
            for i in 0u32..players.len() {
                peak = max(peak, players[i].score);
            }
            let mut found = false;
            for player in players.iter() {
                if player.club.row() == 1 {
                    if player.score > 0 {
                        found = true;
                    }
                }
            }
            self.combined = combined;
            self.peak = peak;
            self.found = found;
        }
    }
}

#[test]
fn ranked_queries_merge_lane_ties_and_join_by_reference_on_gpu() -> Result<()> {
    use tournament::{Board, Club, Player};
    let mut builder = tournament::builder();
    builder
        .create(2, |i| Club {
            multiplier: 1 + i as u32,
        })
        .create(99, |i| Player {
            club: (i % 2) as u32,
            score: match i {
                2 | 34 | 68 => u32::MAX,
                97 => 9,
                _ => 0,
            },
        })
        .create(1, |_| Board::default());
    let mut world = builder.open(3)?;
    world.advance()?;
    let plan = world.execution_plan()?;
    assert!(
        plan.lines().any(|line| line.contains("Board::in_order")
            && line.contains("players[*].score")
            && line.contains("self.order")
            && line.contains("merges")
            && !line.contains(", 0 merges")),
        "{plan}"
    );
    assert_eq!(
        world.entities::<Board>()?,
        [Board {
            top: 2,
            runner_up: 34,
            last: 97,
            selected: 4,
            first: 1,
            team: 97,
            count: 95,
            found: true,
            eligible: true,
            combined: 6,
            peak: u32::MAX,
            order: 2_346_897,
            small: 15,
            large: 2499 * 2500,
        }]
    );
    Ok(())
}

#[test]
fn sorting_past_capacity_rewinds_on_gpu() -> Result<()> {
    use tournament::{Board, Club, Player};
    let mut builder = tournament::builder();
    builder
        .create(1, |_| Club { multiplier: 1 })
        .create(5, |_| Player { club: 0, score: 9 })
        .create(1, |_| Board::default());
    let mut world = builder.open(4)?;
    let error = world.advance().unwrap_err().to_string();
    assert!(error.contains("SeatsExhausted"), "{error}");
    assert_eq!(world.entities::<Board>()?, [Board::default()]);
    Ok(())
}
