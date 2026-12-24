# bad_econ_timing

Notes when the GPU ran each launch and when shaders were compiled, and puts those times on the CPU's clock. The patched GPU crates in `vendor/` report to it, and `Trace` in [bad_econ_compute](../compute/README.md) reads it. It knows nothing about the economy.

## How it works

- `Listening::open` starts a log and `close` ends it. Only one can be open in a process. When none is open, a launch pays for one atomic load.
- A `Tag` says what the current thread is working on. A launch keeps the tag it was made under, even though another thread hands it to the GPU later.
- A `Batch` is one submission to the GPU. It holds its passes, and each `Pass` holds its start, its end and the launches that ran in it, with their thread groups.
- Launches that can run side by side share a pass, so they share its time. A `Pass` cannot say how much of that time each one took.
- A `Compilation` is one shader being translated, built or loaded.

## Lining up two clocks

The GPU stamps its passes with its own clock. Every batch must start after the CPU submitted it and end before the CPU heard that it was done. Each batch therefore puts bounds on the difference between the clocks, and `Bounds` narrows them over all batches. `Bounds::doubt` is how far off the result can still be, about 0.02 ms on Metal and 0.1 ms through `wgpu` in the tests.

## Backends

| Backend | How passes are timed |
| --- | --- |
| Metal | Timestamps at the start and end of each encoder. |
| `wgpu`, for Vulkan and others | Timestamp queries around each compute pass. |
| Either one without timestamps | The whole batch: from Metal's own start and end, or on `wgpu` from when it was submitted to when it was done. |

## Tests

The tests here need no GPU. The tests in `crates/compute/src/gpu/tracing.rs` and `crates/core/src/world/simulations.rs` take traces on the GPU, through Metal and through `wgpu`.
