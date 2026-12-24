# bad_econ_viewer

The desktop viewer, built with Bevy. It charts prices, jobs, population and companies while the simulation runs. It holds no model rules: the simulation runs on its own thread and the window only shows what it reports.

```sh
cargo run --release --features viewer -- view
cargo run --release --features viewer -- view --people 100000 --seed 7
cargo run --release --features viewer -- view --scenario scenarios/railway.json
```

The world options are listed in the [main README](../../README.md#run-it). A run starts paused on the **Overview** dashboard.

## Keys

| Key | Action |
| --- | --- |
| **Space** | Run or pause. |
| **N** | Advance one day. |
| **1**, **2**, **3** | One day every two seconds, two days a second, or as fast as possible. |
| **R** | Discard the run and start the scenario again. |
| **C** | Compare with the next seed. |
| **G** | Show the next chart. |
| **Esc** | Go back to the dashboard. |
| **H**, **F** | Inspect the first household or the first firm. |
| **Tab**, **Shift+Tab** | Inspect the next or previous one. |
| **M** | Turn sounds on or off. |
| **V** | Turn flashes off or on. |

## Pages

- **Overview**, **Market**, **Industry**, **Population** and **Finance** group the charts. Open a chart to see exact values, and click a legend entry to isolate that series.
- **Time range** sets 30 days, 1 year, 5 years or all history for every chart. Hovering over a plot marks the same day on the others.
- **Companies** ranks businesses by worker capacity, highest profit or lowest profit. **Inspect site** opens one site's accounts.
- **Parliament** has a slider for every [statute](../domain/README.md) and shows the public funds. A change applies from the next day while the run continues. **Restore launch law** returns to the scenario's own law. The **Treasury** chart under **Finance** follows the funds over time.
- The regional survey shows where open sites cluster, or unmet bread demand with **Bread shortage**. Click a firm on it to inspect it.
- **Compare seed** keeps the current history, starts the next seed under the law in force, and runs it to the same day.
- The window follows the system appearance. **Dark mode** overrides it for the session.

## How it fits together

- `src/worker.rs` runs the `Simulation` on a thread. The window sends it `Control` messages and wakes when it publishes a day.
- `src/lib.rs` holds the shared `Display`, the keys and what each action does.
- `src/model.rs` defines the menus and every chart. Add a chart there.
- `src/ui.rs`, `src/presentation.rs` and `src/graph.rs` lay out and draw the dashboard. `src/atlas.rs` draws the survey, `src/companies.rs` and `src/parliament.rs` their pages.
- `src/verification.rs` is the self-check behind `view-check`. It clicks through the viewer, fails if that takes more than two minutes or something goes wrong, and saves the frames it checked as `bad-econ-viewer-*.ppm` in the system's temporary folder.

Artwork, fonts and sounds are compiled in from `assets/`.
