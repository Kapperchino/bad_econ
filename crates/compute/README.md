# bad_econ_compute

The GPU layer: it opens the device, launches kernels, hands out buffers and provides sorted, summed and packed building blocks. It knows nothing about the economy, its tables or its days. Tables and rules are built on it in [core](../core/README.md).

## Modules

| Path | What it holds |
| --- | --- |
| [src/gpu/device.rs](src/gpu/device.rs) | `Device`: opening, buffers, uploads, readbacks, memory checks |
| [src/gpu/memory.rs](src/gpu/memory.rs) | `MemoryBudget` |
| [src/gpu/shelf.rs](src/gpu/shelf.rs) | Reuse of large buffers |
| [src/gpu/packed.rs](src/gpu/packed.rs) | `PackedBuffer`, a compressed copy of a buffer |
| [src/gpu/profiling.rs](src/gpu/profiling.rs) | `LaunchMeter`: launch counts and durations |
| [src/gpu/ledger.rs](src/gpu/ledger.rs) | `Ledger`: what the CPU did, and within which phase, market and round. `Device::within` adds a label |
| [src/gpu/tracing.rs](src/gpu/tracing.rs) | `Trace`: the ledger next to what the GPU ran, on one clock |
| [src/system](src/system/mod.rs) | Kernels as systems, launches, thread groups |
| [src/threads.rs](src/threads.rs) | `hurry` and `hurried`: threads a day waits on run ahead of background programs |
| [src/parallel](src/parallel/mod.rs) | Prefix sums, sorts, sums by key, searches |
| [src/storage](src/storage/mod.rs) | `Ticks`, bounds-checked words, fault words, row layouts |

Start with `Device` and `dispatch` in [src/system/dispatch.rs](src/system/dispatch.rs). The tests beside each parallel block show how to call it.

## Device

- `Device::headless` opens a GPU without a window. On macOS it uses Metal, prefers a discrete GPU and needs the Metal 3 family. Elsewhere it asks wgpu for a high-performance adapter.
- `Device::import` wraps a wgpu device that the caller already has. The device must support 64-bit integers in shaders.
- `Device::shared` returns one device for the whole process, with 64 threads per group.
- Thread groups may be 32, 64, 128 or 256 wide.
- Tests use `testing::device`, behind the `testing` feature.

## Memory

`MemoryBudget` says how much memory the process may use:

| GPU | Budget |
| --- | --- |
| Discrete | Its memory less 2 GiB |
| Shares system memory | Installed memory less 6 GiB, and never more than the device's own limit |
| Reports nothing | 4 GiB |

- `admit_estimate` refuses work whose estimate is over the budget. `Device::admit` does the same for memory already reserved plus a request.
- Buffers of 32 MiB or more from `Device::empty` come from a shelf. A request takes the smallest finished buffer that is large enough and at most twice the size asked for.
- A shelved buffer that goes unused for 16 sweeps is dropped. One that was held for longer, such as a table that has since grown, is dropped at the first sweep after it is let go. `return_idle_memory` is one sweep. `release_memory` empties the shelf at once.
- A buffer from `Device::empty` holds whatever was there before. Clear it or write every word.

## Launches

- A kernel is a function marked `#[system]`. Its arguments declare what it reads, writes and can fault on. The macro itself is in `crates/macros`.
- `Tiling` says how many items a launch covers and how they are split into groups.
- Large launches are rounded up to a grid of groups. The spare groups skip themselves, so a kernel need not guard against them.
- The last real group can still have more threads than items. A kernel must check `members.item` against its count.
- When the GPU supplies the group count, it is taken as exact.
- `Program` runs several kernels in order over several parts, and may join light ones into one launch.
- `Chain` runs the same kernels for many `Instance` values in one launch. Instances must not write a buffer that another instance uses. Kernels that write world tables run one instance at a time.

## Parallel blocks

| Name | Use |
| --- | --- |
| `scan` | Inclusive prefix sum. `ScanHierarchy` gives the room it needs |
| `KeyGroups` | Stable sort by key. Items without a key are left out |
| `TickRows` | Column totals over rows of 64-bit amounts |
| `ColumnCopy`, `patch_words` | Moving columns and writing single words |
| `partition_point` | Binary search inside a kernel |
| `SparseTicks` | Readback of mostly empty amounts, which sends only the strips that hold something |

## Amounts and faults

`Ticks` is an unsigned 64-bit whole number held as two 32-bit words.

- `plus`, `times` and `ratio` return `CheckedTicks`. The caller must `record` or `accumulate` its faults, or an overflow goes unseen.
- `minus` is not checked and wraps. Use it only where the first amount is known to be at least the second. `positive` stops at zero.
- `divide` by zero returns the largest value.
- `Words` reads zero past the end of a buffer and drops writes past the end.
- Kernels report faults by setting words in a control buffer, described in [src/storage/flags.rs](src/storage/flags.rs). Nothing stops on the GPU. The host must read the words and act.

## Packed copy

`PackedBuffer` keeps a lossless copy of a buffer in less space. Core uses it to hold the last audited day.

- Words are packed in blocks of 128. A block stores a mask of its non-zero words, the width of the largest, and then those words at that width.
- A block of zeros takes no space beyond its index entry.
- `Packing` packs into the old copy's buffer and counts the room it needed. When that does not fit, `settled` packs once more into a buffer of the right size.

## Environment variables

| Name | Effect |
| --- | --- |
| `CUBECL_WGPU_MAX_TASKS` | How many launches wgpu gathers into one GPU command. Without it: 512 on Metal, 128 elsewhere |
| `BAD_ECON_PROFILE_DAY_SPAN` | Set to anything, times whole days on the GPU |
| `BAD_ECON_PROFILE_DAY` | The days to time, separated by commas. The default is 30 |
