# bad_econ_research

Four institutions that a scenario can add in its `research` section: labs that discover production methods, equipment that wears out, natural stocks that run down, and households that strike at set odds. [`scenarios/institutions.json`](../../scenarios/institutions.json) uses all four. The section is `ResearchConfig` in `crates/domain/src/research.rs`. Fractions in it are in thousandths.

## Modules

| File | What it holds |
| --- | --- |
| `src/lib.rs` | `Laboratories` builds the tables. `ResearchRuntime` schedules the stages and takes snapshots. Start here. |
| `src/labs.rs` | Discovering and adopting methods. |
| `src/equipment.rs` | Equipment and natural stocks. |
| `src/strikes.rs` | Single-household strikes. |
| `src/nonlinear.rs` | `hazard` and `sigmoid`, computed from a fixed table. |
| `src/audit.rs` | The daily checks. |
| `src/encoding.rs`, `src/layout.rs` | The saved form of the state. |

## Labs

- A lab belongs to one firm and has one researcher, a household. Technologies are bits in four masks: `discovered`, `mastered`, `permitted` and `adopted`. A method can be used only when its technology is in all four.
- Each project is tried once a day when its prerequisites are usable, the firm holds the inputs, the researcher has the time and consent is given. A failed attempt uses up the inputs and the time as well.
- The chance of success is `1 - exp(-effort / scale)`. The scale falls from `pioneer_effort` to `minimum_effort` as the lab's exposure to the technology grows. Exposure rises every day by `exposure_signal`, even without an attempt.
- Under `MasterAndAdoptPermitted`, a discovery that is permitted comes into use at the start of the next day. Under `Manual`, it does not.
- A firm whose `production_requirements` are not met plans no production.

## Equipment and natural stocks

- A packet is one worker's part of a batch. Equipment limits the packets a firm plans, by its remaining service and by its capacity times its condition. Each packet uses up service and condition. Each day, if the firm holds enough of the maintenance good, it spends it to restore condition.
- A natural stock limits a firm to what is left in the ground. After each day it regrows logistically: fastest at half its capacity, and not at all when it is empty or full.
- A firm with either cannot change its capacity. `with_actors` refuses the change.

## Strikes

A listed household stops work for the day with a probability of `sigmoid(score / 1000)`. The score is twice its grievance plus its solidarity, trust, efficacy and peers, minus twice its cost, its risk and 1,500. This is separate from the unions in [labor](../labor/README.md).

## Checkpoints

A snapshot stores a hash of the configuration and of the hazard table next to the state. A checkpoint loads only if both match. After changing a kernel's meaning or the state layout, change `RESEARCH_PROFILE`, so that old checkpoints are refused.
