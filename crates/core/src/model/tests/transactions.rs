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
