# Engine optimization and coverage

The game defines entities, relationships and rules in a Rust `#[model]` module. See the [game guide](README.md) for examples. This page describes engine capabilities and the limits of each optimization. **New** means this pass introduced the listed behavior. **Extended** means the engine already had a related capability. **Existing** identifies facilities that game code can already use.

## Compiler and scheduler

| # | Capability | Coverage and limits |
| --- | --- | --- |
| 1 | Common subexpression elimination | **Extended.** The [scalar pass](../macros/src/model/optimizer/scalar.rs) reuses identical field-based expressions in inline methods, named rules and calculations with row or view arguments. The GPU pass also factors matching unsigned expressions across both branch arms and across a branch and its continuation. Writes to a dependency, a shadowed receiver or an unknown call prevent reuse across that boundary. |
| 2 | Field caching | **Extended.** Repeated field reads can become locals. Compatible [reductions](../macros/src/model/query/scan.rs) can share a projected field while keeping their casts separate. |
| 3 | Loop-invariant code motion | **New.** The source pass can move unchanged field expressions outside a range loop. The GPU pass moves unsigned arithmetic with invariant operands above range and while loops. It leaves memory operations and unproven divisors in place. |
| 4 | Iterator fusion | **Extended.** Independent reductions on a common lazy source can share a traversal, including across eligible scalar bindings or an independent count. Cursor state, ordered adapters, data dependencies and scratch pressure can require separate traversals. |
| 5 | Partial evaluation | **Extended.** The compiler resolves constant boolean conditions, including short-circuiting. It also uses literal range bounds when estimating query work. |
| 6 | Dead work elimination | **Extended.** The compiler removes unreachable constant branches and unused chains of immutable locals computed from pure expressions. Unknown calls, indexed reads, divisions and writes are preserved. |
| 7 | Kernel splitting | **Extended.** The [optimizer](../macros/src/model/optimizer.rs) estimates each eligible assignment from its write and expression cost. A pure inline rule exceeding 48 work units or 24 estimated words can split at assignment boundaries, targeting 32 work units and 24 words per stage. The compiler keeps each immutable local with its last use and only splits after an assignment where no local remains live. A single expression stays intact. Rules with other effects keep their execution order. The scheduler can combine compatible groups again. |
| 8 | Kernel fusion | **Extended.** The [scheduler](src/schedule/compile.rs) checks row ordering, dependencies, gates, cadence, device bindings and live columns before combining passes. |
| 9 | Numeric range inference | **New.** The model compiler tracks lower and upper bounds through unsigned casts, masks, remainders, immutable locals, simple branches and read-only helpers. It uses those bounds for arithmetic and storage layout. The result retains its declared type. |
| 10 | Register pressure management | **New.** Fusion uses estimates of live accumulator words, peak live values weighted by width, outputs carried across rules and distinct columns. The backend still assigns hardware registers. A budget cannot guarantee zero spills. |

## Reusing work

| # | Capability | Coverage and limits |
| --- | --- | --- |
| 11 | Value-based invalidation | **Extended.** For subscribed named writers, [cell stores](src/table/cells.rs) compare one or two stored words before and after an admitted write. Equal values skip row notifications. Column revisions remain conservative. |
| 12 | Incremental subexpressions | **Extended.** The [compiler](../macros/src/model/optimizer/shared.rs) can lift a leading immutable count, sum or expensive pure helper into a derived field. Only that calculation is reused. An increment or other daily action still takes place each turn. |
| 13 | Stable configuration | **New.** [Rule snapshots](src/world/revision.rs) track the identity of fixed settings in inline and named rules. Replacing a setting with `tune` invalidates its consumers, even for an equal value. Closure providers and per-play overrides run dynamically. |
| 14 | Incremental grouped queries | **Extended.** Both named and inline rules can maintain a direct unsigned `sum::<u64>()` or `count()` grouped by a required reference with an optional boolean filter. Large groups [update by difference](src/filter/changes/sum.rs). Small groups can recount affected owners. |
| 15 | Incremental eligibility | **Extended.** A leading multi-field predicate in an eligible daily method can be cached as a derived boolean. Sparse producers can refresh only affected predicates. Keeping a predicate current does not suppress the action on rows that remain eligible. |
| 16 | Adaptive sparse execution | **New.** For a single local input and one output, [GPU dispatch](src/filter/changes.rs) switches to direct row traversal at 50% occupancy. Other eligible inferred row sets switch at 75%. Explicit change handlers and cooperative workgroups without cached totals keep their selected row set. The threshold is a heuristic. |
| 17 | Fused, partitioned and multi-key rules | **Extended.** Compatible [named rules](src/world/launch/derived.rs) share a union of changed inputs. Proven `#[partitioned]` writers refresh each selected row across its keys when the key count divides the workgroup width. Separate physical table partitions, uncertain paths and narrow outputs restrict reuse. |
| 18 | Demand-driven execution | **New.** `view.evaluate(&mut world)?` follows [compiled producer links](src/schedule/compile/dependencies.rs) across phases, executes eligible daily derived steps in order, then reads the projection. Stateful, timed, gated and opaque steps form boundaries. A fused group runs as a unit. Ordinary reads never run the schedule. |

## Memory and GPU execution

| # | Capability | Coverage and limits |
| --- | --- | --- |
| 19 | Layout selection | **Extended.** The [layout pass](../macros/src/model/optimizer/layout.rs) chooses internal field order and widths for inline models. The public entity keeps its Rust field order. Treat changes to generated storage as schema changes when persisting checkpoints. |
| 20 | Column packing | **Extended.** Eligible bounded `u64` assignments can use one word. Unproven amounts keep two words. The existing width checks handle oversized values and retry after widening when a turn outgrows its storage. |
| 21 | Hot and cold fields | **New.** A static count of direct field references places frequently used columns first in the table, preserving declaration order on ties. This groups columns by estimated use within the same allocation. |
| 22 | Shared-memory caching | **Extended.** The [network search](src/model/network/resident.rs) keeps edges, distances and first hops in shared memory when the whole problem fits. The device must offer at least 10,248 bytes per workgroup. |
| 23 | Work distribution | **Extended.** Query plans choose lanes or workgroups using estimated work and live sizes. [Audit reductions](src/world/totals.rs) cap initial groups per channel using device core count and stride over the remaining rows. |
| 24 | Persistent execution | **Extended.** For a fresh network with 32–512 edges and at most 512 nodes, one eligible workgroup can stay resident across relaxation rounds. Larger searches retain the parallel or serial fallback. |
| 25 | GPU-resident control flow | **Extended.** The resident search tests convergence on the GPU, first for distances and then for first-hop ties. Row journals write indirect dispatch sizes on the GPU. Reading results and checking faults still involve the host. |
| 26 | Temporary-buffer lifetimes | **Extended.** [Runtime vectors](src/model/vector.rs) with overlapping lifetimes get distinct slots. The compiler can reuse a slot once the last compatible reader finishes. Ordered later launches can reuse a table's slot when its capacity is sufficient and at most twice the requested size. |
| 27 | Workload specialization | **Extended.** The planner uses population sizes and relationship occupancy, and can time eligible reductions on actual turns. Extracted query producers keep this choice of execution plan. |
| 28 | Incremental auditing | **Extended.** Within a checked batch, unchanged whole-column totals can share a reduction and download. Each day still has its own balance check. Tracked sparse writes can refresh individual reduction blocks. Physically partitioned columns and columns without complete tracking require full reductions. |

## Game programming and inspection

| # | Capability | Coverage and limits |
| --- | --- | --- |
| 29 | Ordinary collections | **Extended.** Slice and range iterators support lazy adapters, bounded arrays and runtime-sized GPU vectors. `last()`, `min_by_key` and `max_by_key` return engine matches with original indices. The [guide](README.md#lazy-iterators) lists the supported Rust subset. |
| 30 | Relationship traversal | **Extended.** Follow typed references, join by keys, traverse reverse references with `related` in named or inline rules, or use nested `flat_map`. General traversals can run even when a unique reverse invalidation path cannot be proven. |
| 31 | Transactions | **Existing.** [Transactions](README.md#transactions) combine requirements, transfers, protected balances, partial fills and ranked or rotating batches across suppliers. They operate on engine-managed resources. |
| 32 | Automatic scheduling | **Existing.** The [dependency graph](src/schedule/graph.rs) orders readers and writers, resolves conflicts and schedules lifecycle work. Timing and event declarations express game-specific ordering. |
| 33 | State machines | **Existing.** Plain enum variants define entity states. Methods implement transitions using timers, messages or ordinary conditions. See [Epidemic](examples/epidemic.rs). |
| 34 | Spatial queries | **Existing.** Grids and indexed positions support neighboring cells, radius, rectangle and nearest-neighbor searches. See [Flock](examples/flock.rs). |
| 35 | Graph algorithms | **Extended.** Small graphs support paths, reachability, weak components and maximum flow. The [network API](src/model/network.rs) also caches route trees, gathers batches of destinations and repairs cost decreases on eligible large graphs. |
| 36 | Compiler diagnostics | **Extended.** `world.execution_plan()?` shows definitions, dependencies, fusion budgets, selection and reuse decisions. A named rule can also be inspected with `world.explain_rule`. |
| 37 | Source-level profiling | **New.** Optional [source summaries](../compute/src/system/source.rs) group static operations, global load and store sites, and regions by source location. GPU time remains measured at submission or rule granularity. |
| 38 | Hardware-independent optimization | **Extended.** [Capabilities](../compute/src/gpu/capabilities.rs) guide fusion, subgroup strategy, shared memory and binding budgets. Plans fall back when a device lacks the required facilities. Results from Metal establish behavior on the tested Mac only. |

## Shared compiler analysis

The [model compiler](../macros/src/model/ir.rs) keeps the source expressions needed for diagnostics and code generation. It analyzes a rule in several connected steps.

1. [Statements and expressions](../macros/src/model/ir/block.rs) identify local bindings, field stores, control flow, mutation targets and known scalar bounds. Storage layout and change tracking inspect the same writes.
2. [Control flow](../macros/src/model/ir/flow.rs) assigns typed values to definitions and joins the versions reaching each branch or loop exit. The compiler follows their uses when deciding which pure locals it can discard.
3. [Iterator chains](../macros/src/model/ir/chain.rs) describe the source, adapters, cursor, grouping and terminal operation. A required relationship stays a relationship during lowering. [Ordered stages](../macros/src/model/ir/ordered.rs) describe prefix scans, allocations and distribution fallbacks. Parallel and serial emission use the same scan and allocation operands.
4. [Query analysis](../macros/src/model/ir/query.rs) records dependencies, checks read-only operands and classifies the effect of the consumer. The [statement sequence](../macros/src/model/ir/sequence.rs) keeps queries in order with ordinary statements and delegated calculations. Its plan decides which work can run cooperatively, which must stay serial and which follows a query on the group leader.

The [code generator](../macros/src/model/query.rs) emits Rust for CubeCL from these plans. The backend uses CubeCL values and the same [unsigned arithmetic library](../ir/src/lib.rs) as the model compiler. Separate compilation limits which functions the model compiler can inspect.

| # | Capability | Coverage and limits |
| --- | --- | --- |
| 39 | Shared representation | [Statements](../macros/src/model/ir/block.rs) identify local bindings and field stores. Named and inline rules use the same [grouped sum](../macros/src/model/ir/aggregate.rs) description. Unknown calls limit what the compiler can infer. |
| 40 | Analysis across helpers | The [helper analysis](../macros/src/model/ir/helper.rs) follows read-only methods and free functions inside the same model through immutable scalar parameters, local bindings and conditional results. It records field dependencies, result bounds, effects and cost. Population helpers expand into their callers. Recursive calls, shadowed function names and separately compiled bodies remain opaque to this analysis. |
| 41 | Reusing expressions | Derived rules can share values until a conflicting write. Within a GPU program, [common expression elimination](../../vendor/cubecl-opt/src/passes/simple_cse.rs) also checks the reverse operand order for commutative integer operations. Reuse requires an available result in scope and matching types and memory state. |
| 42 | Arithmetic ranges | The [model scope](../macros/src/model/ir/scope.rs) refines immutable unsigned locals after comparisons with integer literals or other bounded locals on either side of the comparison and bounds induction variables in literal integer ranges. Branch-local bindings stay inside their scopes. The [GPU range pass](../../vendor/cubecl-opt/src/passes/ranges.rs) follows unsigned 32-bit and 64-bit values through casts, arithmetic and selections. It folds proven constants, forwards redundant operations and narrows safe calculations. Possible overflow or a possible zero divisor prevents narrowing that operation. |
| 43 | Division and remainder | For a proven nonzero divisor, a preceding quotient with the same operands can supply the remainder using multiplication and subtraction. The quotient must be available on every path to the remainder. |
| 44 | Record decomposition | A direct field extraction can reuse the corresponding constructor operand when the types match. Arbitrary records held in memory still require loads. |
| 45 | Dead work | Backward liveness removes unused chains of pure assignments to immutable locals. Conditional execution and potential faults restrict reuse and removal. |

Query dependency checks include range limits, join keys, window sizes and keys, ranking limits, candidate sets, reduction seeds, allocation inputs and fallback weights. A query that needs an earlier result consumes it after the producing traversal finishes. Explicit mutations in read-only operands are rejected. Keep hidden side effects out of external functions that the compiler cannot inspect.

Inline methods can express a relationship with an ordinary filter. The [relationship pass](../macros/src/model/optimizer/graph/relationships.rs) checks the reference target and optional row-local conditions before planning shared reductions and incremental updates. The [tariff example](README.md#following-changes-through-a-model) illustrates this form. Inferred sparse updates support more than four inputs when each field has a unique route.

## Rule and calculation analysis

The [lowering pass](../macros/src/model/ir/flow/lower.rs) analyzes model functions and low-level systems before their bodies become CubeCL code. The model compiler works with named bindings, projections and Rust types. CubeCL then builds its own instruction graph for the selected GPU backend. Counts at the two levels measure different things.

| Compiler work | What the engine does |
| --- | --- |
| C1 · Types | Looks up inline model fields and signatures. Tracks scalars, links, records, states, tuples, references, closures and collections. Types that require Rust name resolution outside the macro may remain unresolved. |
| C2 · Control flow | Builds blocks for branches, short-circuit conditions, match arms and guards, loops, closure bodies and exits. Each live path has a terminator. Fixed expressions such as `const { good.word() }` keep their input dependencies without adding their host calls to the GPU effects. |
| C3 · Static single assignment | Gives each assignment a version. A join selects one incoming value per predecessor. Loop headers merge the initial version and back edges, including explicit continues. Shadowing creates a fresh binding. |
| C4 · Definitions and uses | Records operands, reverse uses and branch or return operands. Dead-local removal follows those links from retained statements. The existing purity and fault checks still decide which statements qualify. |
| C5 · Aliases | Compares field paths and index selectors. Distinct constant slots of the same base are disjoint. Dynamic indices and compatible borrowed roots can overlap. The compiler shows potential conflicts in the report. |
| C6 · Effects | Classifies reads, writes, faults, calls, iteration, allocation, time, draws, synchronization, transactions, events and population changes. Opaque operations conservatively expose their arguments and possible effects. |
| C7 · Function summaries | During expansion a `#[calculation]` contributes its own summary to the calling system. This follows the helper selected by Rust even when a call uses an import alias or crosses a crate boundary. Multiple expansions of the same summary contribute one entry per system variant. |
| C8 · Dependencies | The [expansion trace](../compute/src/system/trace.rs) brings those summaries together with actual column access and the scheduler's other inputs. A helper that uses time, draws or actions can veto reuse. The scheduler still checks physical accesses, faults, resources and ordering constraints. |
| C9 · Collections | Tracks element types, inclusive length bounds, known capacity bounds, ownership and ordering. Filtering permits zero rows. A zip uses the shorter input. Chaining adds the bounds. Ranking uses its limit. A materialized vector owns its storage. |
| C10 · Numeric bounds | Refines unsigned comparisons in each arm, including bounds from a known collection length. Joins cover both outcomes. Loop-carried integers start with their full width. Potential overflow widens the interval. |
| C11 · Lifetimes | Computes live values backwards to a fixed point, placing each merge operand on the incoming edge that uses it. Tracks storage passed to unknown calls, returned or stored outside its binding. Peak live values include intermediates and do not measure GPU registers. |
| C12 · Verification | Checks predecessor edges, terminators, unique definitions, dominance, incoming merge counts and types, and capacity bounds. Failure points to the function during compilation. Execution plans and source profiles report the resulting facts and conservative boundaries. |

The source analysis can flag a call as opaque while the expansion trace separately identifies a helper that ran there. For an opaque call the source report includes possible reads, writes and faults, even when the traced helper ultimately performs only arithmetic. Unknown calls cannot authorize a rewrite. A function summary describes potential paths through that function. Use a source variant's traced columns to identify the concrete tables the scheduler sees. Functions that a rule never expands do not appear as its dependencies.

## How the compiler chooses rewrites

The [helper analysis](../macros/src/model/ir/helper.rs) recognizes unshadowed local functions, module-relative calls and immutable methods on the current receiver. It propagates the fields and possible faults of a resolved helper. For eligible scalar formulas the compiler evaluates the body again using the caller's argument intervals and intersects the result with the general bound. This can keep a column narrow even when an unrestricted argument would require two words. Separately compiled calls still use the expansion trace. Matching an unqualified method name alone cannot authorize a rewrite.

For a direct projection such as `self.price().fare`, the [projection pass](../macros/src/model/optimizer/projection.rs) can generate a scalar helper before the compiler plans changes. The inline helper must end in a literal of a known `#[value]` type with scalar fields. It must be safe to discard every other field and any unused arguments. For example, a price record can include a daily expiry but a fare derived from a stable cost can stay current across days. Checked computations, unknown calls and ambiguous names keep the full call.

The [expression reuse pass](../macros/src/model/optimizer/scalar.rs) ranks pure expressions by estimated saved work per word and statement of lifetime. It places a binding at the first use, or before a loop for an invariant. At most eight cached words can overlap at each statement, subject to a 24-word estimate that includes the expression being evaluated. Unknown scalar widths count as two words.

The [structured GPU pass](../../vendor/cubecl-opt/src/passes/simple_cse/motion.rs) runs on the expanded CubeCL program before memory-aware common subexpression elimination. It checks opcodes, attributes, types, input identities and the blocks defining those inputs. If two arms compute the same unsigned expression from enclosing values, both can use a single result computed before the branch. An expression also needed after the branch can move to the same point. In a loop, any operation depending on the induction variable, a carried value or a local load stays inside. Each site can lift up to eight words of arithmetic results. Loads, stores, synchronization, floating-point operations, variable shifts and divisions without a proven nonzero literal divisor stay outside this pass.

The [query planner](../macros/src/model/query/packing.rs) considers dependencies in both directions when bringing reductions together. A scalar binding that supplies a filter or a bound must remain before its consumer. A write, opaque call, cursor or order-sensitive operation prevents movement. The derived-column pass checks for a compatible next traversal before caching a leading reduction on its own.

The [storage planner](../macros/src/model/query/storage.rs) gives two vectors the same scratch slot only for matching source plans and element types with nonoverlapping lifetimes. A use outside a recognized local iterator consumer, shadowing or an opaque macro prevents reuse. It can also stream a single-use range collection directly into an immediately following sum when the positive capacity covers the entire literal range and the numeric element types agree. An unproven capacity keeps the checked materialization.

The scheduler keeps the device's binding and column limits. For a prospective fused group, it also bounds the largest estimated live word count among its functions plus preceding outputs by twice the device's live-column budget. This is a planning estimate. Exact register allocation and spilling depend on the target compiler.

## Record updates and incremental execution

The compiler uses the following shortcuts only when it can preserve the original observations and effects.

| Work | Optimization and boundary |
| --- | --- |
| Scalar assignments | The [inline optimizer](../macros/src/model/optimizer.rs) drops direct scalar self-assignments. A conditional assignment whose alternative keeps the same field becomes a guarded write. Watched scalar assignments compare the proposed value before recording the edit. |
| Partial records | The [slot editor](../macros/src/model/storage.rs) lowers `edit_at` into direct array accesses. It follows nested field paths and leaves untouched arrays alone. [Household balancing](../world/src/purses/cohorts.rs) updates six fields per slot. |
| Automatic partial writes | After memory-aware expression elimination the [local store pass](../../vendor/cubecl-opt/src/passes/simple_cse/stores.rs) remembers the last element read or stored in each private array. Storing the same value to the same element is redundant. A different write to that array replaces the fact even when the index might alias. Branches and unknown effects invalidate the facts. Shared and global writes retain their normal semantics. |
| Occupied slots | `Spread::replacement_len` takes the larger of the previous and current occupied lengths. Settlement writes that prefix, including slots vacated by a contraction. This assumes compact input with empty trailing slots. |
| Deferred construction | A [group purchase](src/groups/spread.rs) retains the inputs for the resulting group. Only settlement asks for the new layer. A price inquiry reads the amount alone. Zero-slope distributions skip the nonlinear estimate and a single member needs no slope calculation. |
| Helper calls | The [sharing pass](../macros/src/model/optimizer/shared.rs) follows resolved free functions and methods with scalar arguments. A shared result includes the dependencies of arguments and the helper body. The compiler requires closed expressions, compatible input versions and a supported scalar result. Opaque calls remain separate. |
| Branch splitting | For a daily self-only rule with two independent arms, the larger arm must cost at least 48 work units and at least four times the combined cost of the predicate and the smaller arm. The predicate must be pure and its fields unchanged by either arm. The scheduler may fuse compatible work. |
| Field changes | [Named writers](src/world/launch/derived.rs) can share listeners across a fused launch. Every writer of a watched column must support notification. Stores preserve claims and width checks. Fixed settings permit sparse refresh until the setting changes. |
| Required references | For a conditional expression, the compiler tracks the condition and the linked inputs in both arms. When a reference changes, its row and the downstream rows depending on it are eligible for refresh. A simultaneous edit at the target follows the current reverse relationship. Paths with ambiguous dependencies retain full invalidation. General joins still use their normal plans. |
| Group membership | The [contribution cache](src/filter/changes/sum.rs) uses a sentinel owner for excluded and zero contributions. Counts need only the owner. Sums store one or two additional words according to the input width. Each edit applies the difference to the current total or transfers the contribution across owners. Only owners whose contribution changes enter the work list. Successive journals for the same row see the already updated contribution. The direct cached path skips building the corresponding reverse index. A layout change invalidates the cache. |
| Combining changes | [GPU propagation](src/filter/changes.rs) sends the final hop of every dependency into one work list. An atomic bit per row admits each source once and deduplicates overlapping destinations. Each consumed row clears its own source bit without disturbing neighboring bits. A unique path needs no flags. Intermediate hops use their own list. Packed execution switches to dense traversal only where processing additional rows preserves the result. |
| Audit blocks | Each [checked batch](src/world/totals.rs) starts with full reductions. For an unpartitioned column with at least four blocks, a tracked edit to row `r` marks block `(r / workgroup_width) % blocks`. That block recomputes every channel from current rows. In each clean block one lane copies the previous checked partial for its channel. The whole block skips the local reduction. The final reduction and daily conservation checks still run. Losing the journal forces a fresh scan. |
| Empty work | The launcher can skip empty, unfiltered single-lane row rules with no external resources, gifts, streams, settings, tallies or journals. The GPU supplies indirect dispatch counts for changed rows. |
| Loop scheduling | [Repeated stream stages](src/pipeline/plan.rs) reuse the bound system sequence for compatible stream consumers within one execution. Dynamic steps keep their normal binding path. Empty-stream loops have two rounds in flight and use three status words independent of the iteration limit. The last three rounds omit readbacks whose answers could no longer shorten the loop. Longer loops still use host convergence checks. |
| Execution plans | A [compiled pass](src/schedule/compile.rs) stores an alternative lane configuration for reuse when the adaptive planner chooses it again. The selected lane mode, system key and key count must agree. The engine rebinds runtime data at each launch. This is engine-level command reuse. The backend still submits GPU work normally. |

### From a rule to an incremental update

The engine makes these decisions when it compiles and runs a model. The following boundaries describe the automatic paths.

| Operation | Engine behavior |
| --- | --- |
| Request a derived field | The [schedule](src/schedule/compile/dependencies.rs) indexes phases and the last producer of each column. A producer references the earlier producers of its inputs. On a request the engine checks current settings, follows eligible predecessors and runs the selected steps in schedule order. State-changing rules stay separate from pure named rules during fusion. |
| Propagate changes | Column revisions skip unchanged rules. Journals identify rows. On a unique final reverse path from a single changed parent, sorted distinct member IDs with `last - first == count - 1` form a range. The GPU passes the starting offset and length instead of copying the IDs. Intermediate hops retain lists and overlapping paths deduplicate rows. |
| Maintain a predicate | For a direct daily assignment to a grouped count or wide sum, the [compiler](../macros/src/model/optimizer/graph/contributions.rs) can maintain a row-local boolean expression. Adjacent aggregates in the same implementation can share identical expressions. An intervening unrelated method ends that sharing. |
| Maintain a shared index | Unchanged inputs reuse the current index. Required references and codes with more than 8,192 rows and at most 65,535 row workgroups can [repair stable order](../compute/src/parallel/group/repair.rs) after up to eight key changes. The GPU compares keys, binary searches the old order for moved members, adjusts positions for removals and insertions, then rebuilds the ranges. More changes select radix sorting on the GPU. Each route still inspects the keys. Optional links, general sorted views and incompatible layouts rebuild after invalidation. |
| Select candidates | An [index](src/index/ranked.rs) for a global integer minimum, maximum or top or bottom one to eight rows stores a tree with fanout 32. Every node retains row IDs, scores and a change flag. On invalidation each leaf checks the retained winners and potential challengers. Only changed winners or scores propagate upward. Ties prefer the smaller source index. Each method can bind three distinct selections before falling back to direct traversal. |
| Bound a score | The [score analysis](../macros/src/model/query/ranking.rs) can use the cheaper operand of unsigned OR as a lower bound or AND as an upper bound. Unsigned addition is monotone in each operand only when overflow is ruled out. The compiler requires pure supported row expressions and a cost advantage. |
| Follow a join | For a sum over a reverse relationship followed by a join to a separate population through a required reference, the compiler can replace the join with a linked load. The engine then tracks edits to both the reference and the linked scalar. Arbitrary many-to-many joins retain their iterator plans. |
| Maintain a mapped collection | A direct `sum::<u64>()` over an eligible mapped expression can use an internal amount column. Supported expressions combine row fields, literals, integer casts, comparisons, boolean operations, bitwise operations, addition, subtraction and multiplication. Unrecognized expressions keep their normal traversal. |
| Calculate differences | The generated amount and predicate feed the same [checked sum or count](src/filter/changes/sum.rs) as a direct field. It remembers old contributions, handles owner changes and reconciles concurrent edits before validating the result. |
| Check conservation | A retained journal marks dirty reduction blocks. Clean blocks copy valid partials and the final reduction still checks the complete total. Untracked edits invalidate the affected cache. |
| Choose sparse or dense work | Sparse dispatch reserves row IDs up to the applicable threshold, rounded to the dispatch width. The GPU uses the actual selection count to choose the traversal. Explicit handlers and cooperative work without a cached total preserve the exact selection. |
| Inspect the result | The [DuckDB profile](../../examples/diagnostics.md#inspect-incremental-work) includes cache decisions, causes of invalidation, selections, rows or blocks avoided and the measured GPU time of the corresponding systems. Normal simulation days do not read the counters back. |

### Updating a range of groups

When an ordered population is divided into groups, changing the size of one group can move members across several boundaries. [Repartition](src/groups/spread.rs) tracks the first and last affected slots. A slot is unchanged when its starting offset and size are both unchanged. The two offsets are cumulative counts, so they can agree again after a later group absorbs the difference.

For example, changing group sizes from `[2, 4, 4, 4, 4]` to `[2, 3, 4, 5, 4]` affects slots `1..4`. Slot 2 still holds four people but begins one person earlier. [Wallet alignment](../world/src/purses/cohorts.rs) reads and writes the cohort columns only within that range. Cash balances can change independently and still have their own writes. Use a full calculation if an operation changes the order of members or edits fields outside the range.

[Ranked storage](../macros/src/model/storage.rs) shifts one field at a time, following nested columns recursively. The distribution operations that retain at most one layer for each input can reuse the consumed prefix of their own arrays. Each iteration reads the source layer before inserting its retained portion, so the insertion always finishes before the next unread slot. Operations that can retain multiple layers per input still use a separate output. Public layer reads within capacity return an empty layer for vacated slots.

## Exact weighted allocation

The [ordered iterator compiler](../macros/src/model/query/ordered.rs) lowers serial loops and cooperative rounds from the same list of steps. A tuple of amounts shares one weight expression and one total. Each amount keeps its own cumulative result. Adjacent steps may also reuse an identical call to a resolved, read-only scalar helper with no column dependencies and simple immutable arguments. Opaque calls keep their original evaluations. The compiler reports these choices in the execution plan.

In a serial allocation with a `u32` total, the [engine](src/groups/split.rs) limits each weight to the remaining count before narrowing it. For an amount `a`, cumulative count `c` and positive total `d`, the running result is `floor(a × c / d)`. Subtracting the saved result from the new result gives the current share. If the counts add up to the total, these differences sum to exactly `a`. The wider path remains available for `u64` totals. Cooperative rounds use the existing parallel prefix calculation.

The [bounded arithmetic](../compute/src/storage/words.rs) keeps the full 96-bit product of a 64-bit amount and a 32-bit weight. With the weight capped by the denominator, the highest word is strictly smaller than the positive denominator and the quotient fits 64 bits. A zero whole gives a zero portion. Both division steps use the same normalized divisor. General ratios that can overflow still report their arithmetic faults.

For the division itself, write a normalized divisor as `D = h × B + l`, with `B = 65536` and `h ≥ B/2`. The partial dividend is `head × B + next` with `head < D`. The first estimate `q = floor(head / h)` is at most `B + 1`. Its low product `q × l` fits in 32 bits since `(B + 1) × (B - 1) = 2³² - 1`. Compare it with `(head - q × h) × B + next`. When the product exceeds that value, one correction is needed. A difference strictly greater than `D` needs a second correction. The difference is always less than `2D`, so both corrections can be calculated from the same operands.

## Packing rows by workload

The [row selector](src/filter.rs) handles expensive independent rules with a read-only guard. An automatic guard reading one count column on its own row can use that count as a cost estimate. The source table must have one stored word per row for this column, with no shared partition or row offset. Explicit filters and prepared updates keep their own order.

The [packing pass](src/operator/workload.rs) preserves the guard's admission decisions. It groups admitted rows within each 256-row block into counts of 0–1, 2–8 and 9 or more. Three ten-bit counters share one prefix scan. Each block contributes at most 256 entries, so no count carries into the next field. The groups retain the original row order internally. A second scan across block totals puts each block's output next to the previous one. The existing indirect dispatch visits the resulting row IDs, with no CPU readback of counts.

These cutoffs are heuristics. Grouping can help divergent branches and hurt memory locality. The engine defaults to ordinary compaction. A driver can use `gpu::workload::RowPacking::discover()` for a representative window and `RowPacking::by_count` to try a candidate on a fresh device configuration. See [packing comparisons](../../examples/diagnostics.md#tune-workload-packing) for the paired replay and DuckDB decision.

Separately, simple serial reductions over literal ranges of up to four elements can expand directly into straight-line code. Empty ranges keep the reduction's initial result. A singleton executes the body once with the original starting value. Ordered and cursor-based traversals retain their usual lowering. The compiler reports these decisions in `compiler_plans.optimizations`.

## Inspect a run

Use `world.execution_plan()?` after several turns to see which rules reused work. The [GPU scenarios](src/model/tests/engine.rs) exercise tuning a tariff before a turn, keeping daily actions intact and restoring a checkpoint. The [named scenarios](src/world/launch/derived.rs) cover overrides, changing providers, overlapping updates, per-key writes and filtered sums.

To inspect code generated for a particular workload, use `profile --sources` with the [DuckDB CLI](../../examples/diagnostics.md).

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ profile --sources --people 1000000 --groups 10000 --skip 1 --days 1 --label rules
```

Find a rule name in `gpu_systems` for measured launches and time. Its entries in `source_lines` describe the code expanded for cached variants. A variant may have been compiled before the measured day. Each entry has a definition and a source location. Generated operations without a line use the definition. Counts describe the intermediate representation before backend optimization. A load inside a loop contributes one site regardless of trip count. Use a separate run without `--sources` for performance comparisons.

The [unsigned integer pass](../../vendor/cubecl-opt/src/passes/unsigned.rs) runs after helper expansion and scalar replacement in the C++ family of backends, including Metal, and in WGSL. It uses the intermediate representation’s scalar types. An unsigned division by a constant power of two becomes a right shift. A remainder becomes a mask. When two extended 32-bit words form a 64-bit value, extracting either half can reuse the original word. A 32-bit unsigned value extended to 64 bits has a zero high word, so the following constant propagation pass can remove branches that depend on it.

The [metering example](examples/metering.rs) compares incremental updates with an explicit daily recount and verifies both totals. The [economy benchmark](../../examples/metal-replay.md) measures the full simulation.
