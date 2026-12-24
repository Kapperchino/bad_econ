# bad_econ_analytics

An input-output solver behind the `analyze` command. It works out how much labor each good embodies and what a planned output requires. It is separate from the simulation: it reads a request file, not a running economy.

```sh
cargo run --release -- analyze --analysis scenarios/analysis.json
```

## Request

[`scenarios/analysis.json`](../../scenarios/analysis.json) is a complete example. `AnalysisRequest` in `src/request.rs` defines the fields.

| Field | Meaning |
| --- | --- |
| `goods` | Square matrix. Row `i`, column `j` is the amount of good `i` used up to make one unit of good `j`. |
| `labor` | Hours of each occupation (rows) to make one unit of each good (columns). |
| `weights` | How much an hour of each occupation counts. |
| `final_demand` | The output wanted of each good. |
| `scale` | How many ticks make one unit. Vectors and results are whole numbers of ticks. |
| `goods_certificate`, `value_certificate` | A contraction bound, a fraction below 1 and a positive weight for each row, that shows the solver converges. |
| `budget` | How many iterations to run and the error allowed at the end. |
| `reference_occupation` | The occupation whose value the normalized results are measured against. |
| `research`, `reproduction`, `valuation`, `comparator` | Optional parts, below. |

- `research` adds the inputs and hours of research attempts to the plan and its value.
- `reproduction` adds the goods and training that workers need, and solves for goods and labor values together.
- `valuation` lists the hours behind single goods, and the capability labels a good inherits from its inputs or from declared dependencies.
- `comparator` compares `living`, an amount of labor in the same ticks, with the plan's value and reports the surplus and its rate.

## Results

Quantities and values come as an `Estimate` with a low and a high bound. They are computed with 32-bit floats on the GPU and widened by the solver's error, so ticks above 2²⁴ are rounded. A result can also say why there is none:

| `Diagnostic` | Meaning |
| --- | --- |
| `Available` | The certificate holds and the error is within the tolerance. |
| `Inadmissible` | The matrix expands in every row under the certificate's weights, so there is no solution to certify. |
| `UnresolvedAccuracy` | The certificate fails in some row, the error stayed above the tolerance, or a divisor may be zero. |
| `Inapplicable` | The request did not ask for it, or the divisor is zero. |
| `MissingData` | A valuation was asked for without capability labels. |

A vector or a side of a matrix can have up to 65,535 entries, and a matrix up to 1,048,576 cells.

`src/device.rs` holds the solver, `src/accounts.rs` the economics, `src/systems.rs` the kernels and `src/capabilities.rs` the label search.
