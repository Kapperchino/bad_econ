# How the engine runs a turn

A [model](README.md) defines the game rules. The engine compiles them into GPU work, schedules conflicting accesses and checks the result. Use `world.execution_plan()?` to see which choices it made.

## Rule and calculation analysis

The [model compiler](../macros/src/model/ir.rs) tracks types, control flow, field accesses and effects through rules and calculations. It checks which values can reach each use, which references might name the same cell and where evaluation can fail. Unknown calls and ambiguous writes restrict optimization.

| What the compiler can prove | What it can do |
| --- | --- |
| An expression is pure and its inputs stay unchanged | Reuse a field load, move an invariant calculation outside a loop or remove unused work. |
| Unsigned values stay within bounds | Narrow intermediate arithmetic or pack storage while preserving the declared type and checked results. |
| Reductions visit the same rows independently | Share one traversal. Ordered operations, cursor state or dependencies can require separate passes. |
| Two temporary collections have compatible layouts and disjoint lifetimes | Reuse storage. A result retained by the caller keeps its own allocation. |
| Each row has a unique writer | Omit redundant ownership checks. Ambiguous writes require row or cell claims. |

The [scheduler](src/schedule/compile.rs) orders conflicting rules and tracks producers for each column. Compatible steps can fuse when row order, cadence, gates, bindings and estimated live values permit. Large pure rules can split at assignment boundaries. Estimates guide these decisions. The GPU driver controls register allocation.

## Record updates and incremental execution

Consider a gauge whose reading appears on several dials. A pure rule copies the reading through each dial's required `Ref<Gauge>`. The first evaluation fills every dial. A later change to one gauge lets the engine follow a reverse index to just its dials. If nothing changed, it can skip the launch.

- **Invalidation.** Column revisions identify affected rules. Row journals narrow the work to changed inputs. A restore, an untracked write or an ambiguous relationship can require a full refresh. Replacing fixed settings with `tune` invalidates consumers.
- **Grouped totals.** The [contribution cache](src/filter/changes/sum.rs) tracks prior values, filters and owners. Moving an item removes its old contribution and credits the new owner. Small groups can be recounted.
- **Selection.** [Ranked indexes](src/index/ranked.rs) retain winning rows and scores. Ties use the lower source index. Dense changes can make a full traversal cheaper than a list of row IDs.
- **Actions.** A cached predicate can save work while a daily action still runs. Explicit change handlers keep their selection. A view's `evaluate` follows derived producers without advancing time or replaying actions.
- **Audits.** [Checked totals](src/world/totals.rs) can reuse clean blocks. Dirty blocks recompute their partials and the final reduction still checks conservation.

### Updating a range of groups

[Repartition](src/groups/spread.rs) compares both the size and starting offset of each ordered group. Changing `[2, 4, 4, 4, 4]` to `[2, 3, 4, 5, 4]` affects slots `1..4`. Slot 2 still holds four people but starts one person earlier. The unchanged prefix and suffix are reusable only while member order stays fixed.

## Exact weighted allocation

For amount `a`, cumulative weight `c` and positive total `d`, the running allocation is `floor(a × c / d)`. A row receives the difference from the previous result. Three equal weights split ten units into 3, 3 and 4. If the weights sum to `d`, the shares sum to exactly `a`.

The [allocation compiler](../macros/src/model/query/ordered.rs) can share weights among several amounts while rounding each independently. Ordered loops preserve source order. Cooperative rounds use prefix sums. See [Irrigation](examples/irrigation.rs).

## GPU execution

### Just-in-time GPU specialization

The model compiler estimates query work and restricts each traversal to legal implementations. When a bound depends on the live population, the launcher selects a mode before dispatch. The compiler expands that mode as a [compile-time value](../compute/src/system/group.rs). A single-lane sum uses the local value directly. A full subgroup sum uses a subgroup instruction. A workgroup sum emits a shared reduction. The schedule keeps a separate binding for each mode. A change to a traced configuration that could alter dependencies still requires recompiling the schedule.

On Metal devices with 32-lane SIMD groups and subgroup operations, the [query planner](../compute/src/system/query.rs) can share a SIMD group across several rows. This requires an unfiltered, in-order rule with enough independent rows to fill at least 32 workgroups at one lane per row. The compiler supplies cost thresholds for tables, related populations and literal ranges. For eligible reductions above the serial threshold, the planner divides the inner count by that threshold and rounds up to a power of two. Each row gets 2, 4, 8 or 16 lanes. Larger queries can use the full SIMD group or a workgroup. The largest requirement among the rule's queries determines its width. These decisions use the program, current dimensions and device capabilities and require no timing history or source recording.

Each [logical group](../compute/src/system/tile.rs) exchanges values only within its own lanes, including in the last partially occupied SIMD group. Checked 64-bit totals in a SIMD group reduce three unsigned pieces of 27, 27 and 10 bits. The upper piece is checked against the space remaining after combining the two lower sums.

### Shader compilation and submission

General and specialized kernels both build Naga IR directly. The [general compiler](../compute/src/kernel/lower.rs) lowers typed operations after expansion has identified mutable locals and shared storage. The [runtime](../compute/src/runtime) caches compiled pipelines per device. Buffer contents, lengths and ordinary scalar values can change between launches.

On [Metal](../compute/src/runtime/metal.rs), the engine uses Naga's binding access and physical buffer ranges to schedule direct and indirect dispatches. Independent operations can overlap. Conflicting accesses require a barrier. A flush submits recorded work. Synchronization also waits for completion and reports errors. Pending reads preserve request-time snapshots. The [portable backend](../compute/src/runtime/portable.rs) passes Naga modules to wgpu.

## Inspect a run

| Question | Where to look |
| --- | --- |
| Which steps fused or reused work? | `world.execution_plan()?` before and after a turn. For one named rule, use `world.explain_rule(&world.instance(rule))`. |
| Why did a turn fail? | `world.inspect_turn()?` advances one turn. Check `outcome`, `culprit()` and any recorded row or cell values. |
| How much work did a change avoid? | [Incremental diagnostics](../../examples/diagnostics.md#inspect-incremental-work) show invalidations and skipped rows or blocks. |
| Did a change improve throughput? | Compare [primed GPU replays](../../examples/performance.md) with the same scenario, seed, audit schedule and workgroup size. Check the final state hash and daily events. |
