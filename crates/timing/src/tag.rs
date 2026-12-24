use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tag(u32);

thread_local! {
    static CURRENT: Cell<Tag> = const { Cell::new(Tag::NONE) };
}

struct Restored(Tag);

impl Drop for Restored {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

impl Tag {
    pub const NONE: Self = Self(0);

    pub const fn at(index: usize) -> Self {
        Self(index as u32)
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub fn current() -> Self {
        CURRENT.get()
    }

    pub fn within<T>(self, work: impl FnOnce() -> T) -> T {
        let _restored = Restored(CURRENT.replace(self));
        work()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn a_tag_covers_its_work_and_gives_way_to_the_one_around_it() {
        let (outer, inner) = (Tag::at(1), Tag::at(2));
        let seen = outer.within(|| {
            let within = inner.within(Tag::current);
            (within, Tag::current())
        });
        assert_eq!((seen, Tag::current()), ((inner, outer), Tag::NONE));
    }

    #[test]
    fn a_panic_leaves_no_tag_behind() {
        let work = AssertUnwindSafe(|| Tag::at(3).within(|| panic!("the work fails")));
        assert!(catch_unwind(work).is_err());
        assert_eq!(Tag::current(), Tag::NONE);
    }
}
