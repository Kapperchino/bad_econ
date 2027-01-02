pub fn hurry() {
    #[cfg(target_os = "macos")]
    unsafe {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(class: u32, priority: i32) -> i32;
        }
        pthread_set_qos_class_self_np(0x19, 0);
    }
}

pub fn hurried<T>(work: impl FnOnce() -> T) -> impl FnOnce() -> T {
    || {
        hurry();
        work()
    }
}
