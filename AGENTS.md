# Agent standards

## Architectural reasoning
For complex or underspecified problems:

- Prioritize understanding the problem over completing an implementation.
- Derive solutions from first principles.
- Treat the existing architecture as a candidate, not a constraint.
- Explore fundamentally different approaches before selecting one.
- Explicitly identify assumptions and invariants.
- Analyze asymptotic complexity, memory access patterns, scalability, and correctness.
- Consider whether the existing abstraction should be removed rather than extended.
- Do not confuse passing tests with solving the underlying problem.
- When asked a conceptual question, provide a thorough technical analysis without modifying code.
- Do not prematurely converge on the easiest implementable solution.

## Code base guidelines
- Prefer a functional approach whenever possible.
- Use explicit state machines for stateful workflows.
- Avoid nested if else statements whenever possible, replace with concrete states represented by enums.
- No early returns, except propagation with `?`.
- No `ensure!`, `break`, or code comments.
- Use Rust structs and enums to represent domain concepts; prefer named types over tuple-based interfaces.
- Put validation in the relevant type or its constructor. Use new types where useful without overdoing wrappers.
  - Avoid things like fn validate(...) → anyhow::Result<()>, instead use a new type.
- Use typed errors only when callers need to distinguish them for handling.
- Code you write should be as simple as possible, avoid complications.
- Do not use booleans in function parameters, use enums or use two functions, simplify states as much as possible.
- Do not have multiple if conditions, instead encapsulate them into states, rust has enums for a reason.
- All the impl blocks for a type, inherent and trait impls alike, need to be in the same file as the type.
- If that file gets too big, split the type into multiple smaller types instead of spreading its impls across files.

## Git
- DO NOT add your co-sign in the commit message
- Keep the commit message short and sweet
- When merging from a branch to main or a worktree to main, squash the commits before doing so

## Testing
- Make sure to only test on the gpu, it runs much faster