use bad_econ_compute::system::{Cast, SystemSet};
use std::{cell::RefCell, sync::Arc};

#[derive(Clone, Default)]
pub(crate) enum Admission {
    #[default]
    Open,
    Listed {
        stage: &'static str,
        systems: Arc<SystemSet>,
    },
}

thread_local! {
    static ADMITTED: RefCell<Admission> = const { RefCell::new(Admission::Open) };
}

struct Outer(Admission);

impl Drop for Outer {
    fn drop(&mut self) {
        ADMITTED.set(std::mem::take(&mut self.0));
    }
}

impl Admission {
    pub fn during<T>(self, run: impl FnOnce() -> T) -> T {
        let _outer = Outer(ADMITTED.replace(self));
        run()
    }

    pub fn check(casts: &[Cast]) {
        ADMITTED.with_borrow(|admission| match admission {
            Self::Open => {}
            Self::Listed { stage, systems } => casts.iter().for_each(|cast| {
                assert!(
                    systems.contains(cast.kind),
                    "the stage {stage} launches {} without declaring it",
                    cast.spec.name
                );
            }),
        });
    }
}
