use super::{Result, model};

#[model]
mod store {
    #[derive(Debug, PartialEq)]
    pub struct Buyer {
        pub shop: Ref<Shop>,
        pub district: Ref<Treasury>,
        #[conserved(permits)]
        pub permits: u32,
        pub open: bool,
        #[conserved(cash)]
        pub purse: u64,
        #[conserved(goods)]
        pub goods: u32,
        pub accepted: bool,
    }

    #[derive(Debug, PartialEq)]
    pub struct Shop {
        #[conserved(cash)]
        pub till: u64,
        #[conserved(goods)]
        pub inventory: u32,
    }

    pub struct Treasury {
        #[conserved(cash)]
        pub tax: u64,
        #[conserved(permits)]
        pub permits: u32,
    }

    impl Buyer {
        fn buy(&mut self, shops: &mut [Shop], treasury: &mut [Treasury]) {
            let accepted = self.transaction(|| {
                require(self.open);
                self.purse.transfer(&mut shops[self.shop.row()].till, 4u64);
                self.purse.transfer(&mut treasury[0].tax, self.purse / 4u64);
                treasury[self.district.row()]
                    .permits
                    .transfer(&mut self.permits, 1u32);
                shops[self.shop.row()]
                    .inventory
                    .transfer(&mut self.goods, 2u32);
            });
            self.accepted = accepted;
        }
    }
}

#[test]
fn trades_share_a_seller_and_reserve_all_debits_before_settlement_on_gpu() -> Result<()> {
    use store::{Buyer, Shop, Treasury};
    let mut builder = store::builder();
    builder
        .create(5, |i| Buyer {
            shop: 0,
            district: u32::from(i >= 3),
            permits: 0,
            open: i != 2,
            purse: if i == 1 { 4 } else { 8 },
            goods: 0,
            accepted: false,
        })
        .create(1, |_| Shop {
            till: 0,
            inventory: 5,
        })
        .create(2, |_| Treasury { tax: 0, permits: 2 });
    let mut world = builder.open(9)?;
    for day in 0..5 {
        world.advance()?;
        let buyers = world.entities::<Buyer>()?;
        for (index, buyer) in buyers.iter().enumerate() {
            let filled = matches!(index, 0 | 3);
            assert_eq!(buyer.permits * 2, buyer.goods);
            assert_eq!(buyer.accepted, filled && day == index);
            assert_eq!(buyer.goods, if filled && day >= index { 2 } else { 0 });
        }
    }
    let buyers = world.entities::<Buyer>()?;
    assert_eq!(
        buyers.iter().map(|b| b.purse).collect::<Vec<_>>(),
        [2, 4, 8, 2, 8]
    );
    assert_eq!(
        world.entities::<Shop>()?,
        [Shop {
            till: 8,
            inventory: 1
        }]
    );
    let treasury = world.entities::<Treasury>()?;
    assert_eq!(treasury[0].tax, 4);
    assert!(treasury.iter().all(|office| office.permits == 1));
    Ok(())
}

#[model]
mod batch {
    pub struct Dock {
        #[conserved(cargo)]
        pub cargo: u32,
        #[conserved(cash)]
        pub revenue: u64,
    }

    pub struct Ship {
        pub port: Ref<Dock>,
        #[conserved(cash)]
        pub money: u64,
        #[conserved(cargo)]
        pub load: u32,
        pub accepted: bool,
    }

    impl Ship {
        fn load(&mut self, docks: &mut [Dock]) {
            let accepted = self.batch_transaction(|| {
                require(self.load == 0);
                self.money
                    .transfer(&mut docks[self.port.row()].revenue, 5u64);
                docks[self.port.row()].cargo.transfer(&mut self.load, 2u32);
            });
            self.accepted = accepted;
        }
    }
}

#[test]
fn batches_process_each_supplier_in_order_without_overdrawing_it_on_gpu() -> Result<()> {
    use batch::{Dock, Ship};
    let mut game = batch::builder();
    game.create(2, |row| Dock {
        cargo: 5 + 2 * row as u32,
        revenue: 0,
    })
    .create(69, |row| Ship {
        port: (row % 2) as u32,
        load: 0,
        money: if row == 1 { 1 } else { 5 },
        accepted: false,
    });
    let mut world = game.open(5)?;
    world.advance()?;
    let ships = world.entities::<Ship>()?;
    let served = ships
        .iter()
        .enumerate()
        .filter(|(_, ship)| ship.accepted)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    assert_eq!(served, [0, 2, 3, 5, 7]);
    let docks = world.entities::<Dock>()?;
    assert_eq!([docks[0].revenue, docks[1].revenue], [10, 15]);
    assert!(docks.iter().all(|dock| dock.cargo == 1));
    Ok(())
}

#[model]
mod rounds {
    pub struct Seller {
        #[conserved(items)]
        pub items: u32,
        #[conserved(tokens)]
        pub tokens: u32,
        #[conserved(cash)]
        pub till: u64,
    }

    #[derive(Default)]
    pub struct Customer {
        pub seller: Ref<Seller>,
        pub priority: u32,
        #[conserved(items)]
        pub first: u32,
        #[conserved(items)]
        pub extra: u32,
        #[conserved(tokens)]
        pub token: u32,
        #[conserved(cash)]
        pub cash: u64,
        pub confirmed: bool,
        pub later: u32,
    }
    impl Customer {
        fn buy(&mut self, sellers: &mut [Seller]) {
            let filled = self.batch_transaction_by(self.priority, || {
                sellers[self.seller.row()]
                    .items
                    .transfer(&mut self.first, 1u32);
                self.cash
                    .transfer(&mut sellers[self.seller.row()].till, 2u64);
            });
            self.confirmed = filled;
        }
        fn refill(&mut self, sellers: &mut [Seller]) {
            let filled = self.batch_lots_by(2u32, self.priority, || {
                require(self.confirmed);
                sellers[self.seller.row()]
                    .items
                    .transfer(&mut self.extra, 1u32);
                self.cash
                    .transfer(&mut sellers[self.seller.row()].till, 1u64);
            });
            self.later = filled;
        }
        fn bonus(&mut self, sellers: &mut [Seller]) {
            let _given = self.batch_transaction(|| {
                require(self.confirmed);
                sellers[self.seller.row()]
                    .tokens
                    .transfer(&mut self.token, 1u32);
            });
        }
        fn reward(&mut self, sellers: &mut [Seller]) {
            let _given = self.batch_transaction(|| {
                require(self.token > 0);
                sellers[self.seller.row()]
                    .items
                    .transfer(&mut self.extra, 1u32);
            });
        }
        fn leftover(&mut self, sellers: &mut [Seller]) {
            let _given = self.batch_transaction(|| {
                require(self.token == 0);
                reserve(sellers[self.seller.row()].items, 1u32);
                sellers[self.seller.row()]
                    .items
                    .transfer(&mut self.extra, 1u32);
            });
        }
        fn finish(&mut self, sellers: &mut [Seller]) {
            let _closed = self.batch_transaction_by(self.priority, || {
                sellers[self.seller.row()]
                    .tokens
                    .transfer(&mut self.token, 1u32);
            });
        }
        fn rotating(&mut self, sellers: &mut [Seller]) {
            let _closed = self.batch_transaction(|| {
                sellers[self.seller.row()]
                    .items
                    .transfer(&mut self.extra, 1u32);
            });
        }
        fn refund(&mut self, sellers: &mut [Seller]) {
            let _paid = self.transaction(|| {
                sellers[self.seller.row()]
                    .till
                    .transfer(&mut self.cash, 3u64);
            });
        }
        fn rebate(&mut self, sellers: &mut [Seller]) {
            let _paid = self.transaction(|| {
                reserve(sellers[self.seller.row()].till, 5u64);
                sellers[self.seller.row()]
                    .till
                    .transfer(&mut self.cash, 1u64);
            });
        }
    }
}

#[test]
fn fused_transactions_keep_seller_order_reservations_and_individual_outcomes_on_gpu() -> Result<()>
{
    use rounds::{Customer, Seller};
    let mut game = rounds::builder();
    game.create(2, |i| Seller {
        items: [4, 11][i],
        tokens: 1,
        till: 0,
    })
    .create(8, |i| Customer {
        seller: (i % 2) as u32,
        priority: 3 - (i / 2) as u32,
        cash: 3,
        ..Customer::default()
    });
    let mut world = game.open(71)?;
    let save = world.checkpoint()?;
    world.advance()?;
    let plan = world.execution_plan()?;
    assert!(
        plan.contains("fused refill in successive supplier traversals")
            && plan.contains("fused reward in one supplier traversal")
            && plan.contains("fused leftover in successive supplier traversals")
            && plan.contains("fused rebate with exclusive transactions")
            && plan.contains("customer_finish")
            && plan.contains("customer_rotating"),
        "{plan}"
    );
    let customers = world.entities::<Customer>()?;
    for (row, c) in customers.iter().enumerate() {
        let second = row % 2 == 1;
        assert!(c.confirmed);
        assert_eq!(c.first, 1);
        assert_eq!(c.later, u32::from(second));
        let refund = match row {
            0 => 3,
            1 => 4,
            _ => 0,
        };
        assert_eq!(c.cash, u64::from(!second) + refund);
        assert_eq!(c.token, u32::from(row < 2));
        assert_eq!(
            c.extra,
            if second {
                1 + 2 * u32::from(row == 1) + u32::from(row == 3)
            } else {
                0
            }
        );
    }
    let sellers = world.entities::<Seller>()?;
    assert_eq!([sellers[0].till, sellers[1].till], [5, 8]);
    assert!(sellers.iter().all(|s| s.items == 0 && s.tokens == 0));
    world.advance()?;
    let rotated = world.entities::<Customer>()?;
    assert_eq!([rotated[2].cash, rotated[3].cash], [4, 3]);
    world.restore(&save)?;
    world.advance()?;
    assert_eq!(world.entities::<Customer>()?[1].extra, 3);
    Ok(())
}
