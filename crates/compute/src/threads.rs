use cubecl_common::device_handle::hurry_current_thread;

pub fn hurry() {
    hurry_current_thread();
}

pub fn hurried<T>(work: impl FnOnce() -> T) -> impl FnOnce() -> T {
    || {
        hurry();
        work()
    }
}
