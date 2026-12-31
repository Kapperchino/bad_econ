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
