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

#[model]
mod tenders {
    pub struct Bid {
        pub price: u32,
        pub supply: u32,
        pub fee: u32,
    }

    #[derive(Default)]
    pub struct Market {
        pub first: u32,
        pub second: u32,
        pub third: u32,
        pub high: u32,
        pub low: u32,
        pub adjusted: u32,
        pub masked: u32,
    }

    impl Bid {
        fn revise(&mut self) {
            if self.day() == 1 && self.index() == 1024 {
                self.price = 0u32;
            }
            if self.day() == 2 && self.index() == 0 {
                self.supply = 0u32;
            }
            if self.day() == 3 && self.index() > 0 {
                self.supply = 0u32;
            }
            if self.day() == 4 && self.index() == 35 {
                self.supply = 1u32;
                self.price = u32::MAX;
            }
        }
    }

    impl Market {
        fn choose(&mut self, bids: &[Bid]) {
            let best = bids
                .iter()
                .filter(|b| b.supply > 0)
                .bottom_k_by(|b| b.price, 3);
            let high = bids.iter().filter(|b| b.supply > 0).max_by_key(|b| b.price);
            let low = bids.iter().filter(|b| b.supply > 0).min_by_key(|b| b.price);
            let adjusted = bids
                .iter()
                .min_by_key(|b| (b.price & 65535u32) + ((b.fee * b.fee + b.supply) & 255u32));
            let masked = bids
                .iter()
                .max_by_key(|b| b.fee & ((b.fee * b.fee + b.supply) | 3u32));
            self.masked = masked.index;
            self.first = best.at(0).index;
            self.second = best.at(1).index;
            self.third = best.at(2).index;
            self.high = high.index;
            self.low = low.index;
            self.adjusted = adjusted.key;
        }
    }
}

#[test]
fn ranked_candidates_repair_ties_membership_and_empty_queries_on_gpu() -> Result<()> {
    use tenders::{Bid, Market};
    let mut builder = tenders::builder();
    builder
        .create(2051, |i| Bid {
            price: i as u32,
            supply: 1,
            fee: i as u32 & 3,
        })
        .create(7, |_| Market::default());
    let mut world = builder.open(11)?;
    let missing = u32::MAX;
    let cases = [
        [0, 1, 2, 2050, 1],
        [0, 1024, 1, 2050, 1],
        [1024, 1, 2, 2050, 0],
        [missing, missing, missing, missing, 0],
        [35, missing, missing, 35, 0],
    ];
    let opening = world.checkpoint()?;
    for (day, expected) in cases.into_iter().enumerate() {
        if day == 1 {
            let profile =
                crate::world::DayProfile::of(&mut world, |world| world.advance().map(|_| ()))?;
            let report = serde_json::to_value(profile.submissions(&world.device))?;
            let actions = report["incremental"].as_array().unwrap();
            assert_eq!(
                actions.iter().filter(|a| a["action"] == "repair").count(),
                2,
                "{actions:?}"
            );
        } else {
            world.advance()?;
        }
        for market in world.entities::<Market>()? {
            assert_eq!(
                [
                    market.first,
                    market.second,
                    market.third,
                    market.high,
                    market.adjusted
                ],
                expected
            );
            assert_eq!(market.first, market.low);
            assert_eq!(market.masked, 3);
        }
    }
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("incremental ranking for best")
            && plan.contains("inferred score bound for adjusted")
            && plan.contains("inferred score bound for masked"),
        "{plan}"
    );
    world.restore(&opening)?;
    world.run(3)?;
    assert_eq!(world.entities::<Market>()?[0].first, 1024);
    Ok(())
}

#[model]
mod bids {
    pub struct Quote {
        pub cost: u32,
        pub fee: u32,
        pub available: u32,
        pub open: bool,
    }
    #[derive(Default)]
    pub struct Desk {
        pub best: u32,
        pub cost: u32,
        pub backup_cost: u32,
        pub next: u32,
        pub worst: u32,
        pub local: u32,
        pub limit: u32,
    }

    impl Quote {
        fn edit(&mut self) {
            if self.index() == 777 && self.day() == 1 {
                self.available = 2;
            }
            if self.index() == 42 && self.day() == 2 {
                self.open = false;
            }
            if self.day() == 3 && self.available > 0 {
                self.available = 0;
            }
            if self.index() == 17 && self.day() == 4 {
                self.open = true;
                self.available = 4;
                self.fee = 3;
            }
        }
    }

    impl Desk {
        fn pick(&mut self, quotes: &[Quote]) {
            let rows = quotes.iter();
            let open = rows.filter(|q| q.open);
            let eligible = open.filter(|q| q.available >= 2u32);
            let best = eligible.map(|q| q.cost + q.fee).min();
            let pair = eligible.bottom_k_by(|x| x.cost + x.fee, 2);
            let local = quotes
                .iter()
                .filter(|q| q.available > self.limit)
                .min_by_key(|q| q.cost);
            self.best = best.index;
            self.cost = best.key;
            self.backup_cost = pair.at(1).key;
            self.next = pair.at(1).index;
            self.local = local.index;
        }

        fn expensive(&mut self, quotes: &[Quote]) {
            let worst = quotes
                .iter()
                .filter(|q| q.open)
                .filter(|q| q.available >= 2u32)
                .max_by_key(|q| q.cost + q.fee);
            self.worst = worst.index;
        }
    }
}

#[test]
fn compound_eligibility_and_scores_follow_edits_across_rankings_on_gpu() -> Result<()> {
    use bids::{Desk, Quote};
    let mut game = bids::builder();
    game.create(1025, |i| Quote {
        cost: if i == 777 { 1 } else { i as u32 },
        fee: 0,
        available: if i == 42 || i == 988 { 2 } else { 0 },
        open: i != 17,
    })
    .create(3, |i| Desk {
        limit: i as u32,
        ..Default::default()
    });
    let mut world = game.open(123)?;
    let opening = world.checkpoint()?;
    let missing = u32::MAX;
    let expected = [
        [42, 988, 988],
        [777, 42, 988],
        [777, 988, 988],
        [missing; 3],
        [17, missing, 17],
    ];
    for (day, values) in expected.into_iter().enumerate() {
        let profile =
            crate::world::DayProfile::of(&mut world, |world| world.advance().map(|_| ()))?;
        let report = serde_json::to_value(profile.submissions(&world.device))?;
        let actions = report["incremental"].as_array().unwrap();
        if day == 1 {
            assert!(
                actions.iter().any(|entry| entry["system"]
                    .as_str()
                    .is_some_and(|name| name.contains("compute_contribution"))
                    && entry["visited"] == 1
                    && entry["population"] == 1025),
                "{actions:?}"
            );
            assert_eq!(
                actions
                    .iter()
                    .filter(|entry| entry["action"] == "repair")
                    .count(),
                2,
                "{actions:?}"
            );
        }
        for (i, desk) in world.entities::<Desk>()?.iter().enumerate() {
            assert_eq!([desk.best, desk.next, desk.worst], values, "day {day}");
            assert_eq!(desk.cost, [42, 1, 1, missing, 20][day]);
            assert_eq!(desk.backup_cost, values[1]);
            let local = match (day, i) {
                (4, _) => 17,
                (_, 2) | (3, _) => missing,
                (0, _) => 42,
                _ => 777,
            };
            assert_eq!(desk.local, local, "day {day}");
        }
    }
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("incremental eligibility for best")
            && plan.contains("shared ranking index for pair")
            && plan.contains("incremental ranking for pair via direct index read")
            && plan.contains("incremental eligibility for worst")
            && !plan.contains("incremental eligibility for local")
            && !plan.contains("quote_compute_contribution_2"),
        "{plan}"
    );
    world.restore(&opening)?;
    world.run(2)?;
    assert_eq!(world.entities::<Desk>()?[0].best, 777);
    Ok(())
}
