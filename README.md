# Spatial economy

A simulation of an economy on a map, written in Rust.

- People work, farm, shop, move, have children and die.
- Farms, mills, factories, shops, wholesalers, landlords and railways hire them, make goods and trade with each other.
- There are 23 goods and services, from grain and bread to steel, housing, rail transport and horse fodder.
- Time moves one day at a time. Each day is computed on the GPU, so the same model runs with a few households or with millions of people.
- All money and goods are whole numbers. The same scenario and seed always give the same result.
- At the end of every day an audit checks that no money or goods appeared or vanished. If the check fails, the day is undone.
- A desktop viewer charts prices, jobs, population and companies while the simulation runs.

## Run the viewer

You need:

- The Rust toolchain pinned in [`rust-toolchain.toml`](rust-toolchain.toml). `rustup` installs it for you.
- A GPU with Metal 3 on macOS, or Vulkan with `SHADER_INT64` on Linux and Windows.
- On Linux, the ALSA development libraries.

Start the viewer:

```sh
cargo run --release --features viewer -- view
```

This opens the default industrial economy with 10,000 people and seed 42. Add options after `view` to change the world:

| Option | Purpose |
| --- | --- |
| `--people N` | Set the starting population. |
| `--seed N` | Set the seed that generates the world. |
| `--economy agrarian` | Run the simpler food economy. |
| `--experiment NAME` | Pick `baseline`, `shortage`, `transport` or `concentrated`. |
| `--scenario PATH` | Load a scenario file, such as one from [`scenarios/`](scenarios/). |
| `--worker-cohort-size N`, `--farmer-cohort-size N` | Set how many people share one starting cohort. Both default to 10 and accept 10 through 100. |

```sh
cargo run --release --features viewer -- view --people 100000 --seed 7
cargo run --release --features viewer -- view --scenario scenarios/railway.json
```

The viewer starts paused on the **Overview** dashboard.

| Key | Action |
| --- | --- |
| **Space** | Run or pause. |
| **N** | Advance one day. |
| **1**, **2**, **3** | Slow, normal or fast. |
| **R** | Start the scenario again. |
| **C** | Compare with a second seed. |
| **G** | Show the next chart. |
| **Esc** | Go back to the dashboard. |
| **H**, **F** | Inspect a household or a firm. |
| **Tab**, **Shift+Tab** | Inspect the next or previous one. |
| **M** | Turn sound on or off. |
| **V** | Turn flashes down or back up. |

Around the dashboard:

- Pick a register along the top: **Overview**, **Market**, **Industry**, **Population**, **Finance** or **Companies**.
- Change **Time range** to update every chart.
- Hover over a plot to mark the same day on every chart.
- Open a chart to see exact values. Click a legend entry to isolate that series.
- The regional survey shows where open sites cluster. Select **Bread shortage** to see unmet demand in each survey square.
- Click a firm on the regional map to inspect its accounts.
- **Companies** ranks businesses by worker capacity or daily cash profit. **Inspect site** shows one facility's accounts and its owner's stubbornness.
- **Compare seed** overlays a second run.
- The viewer follows your system appearance. The **Dark mode** switch in the footer overrides it for the session.

To run without a window, save results, or resume from a checkpoint, see the [command line reference](CODEBASE.md#command-line).

## Simulations

Every run starts from a scenario: a seed, a map, a population and a set of firms. You can generate one from a few options or write one as a JSON file. There are two economies. `industrial` is the default and uses all 22 goods. `agrarian` is a simpler food economy.

**People**

- People are grouped into cohorts. A cohort shares a budget, an inventory, a location and an employer.
- People age, have children and form new households. They die of natural causes, dangerous work, hunger and cold.
- Households buy bread and heating fuel first, then clothes, furniture and other goods.
- Generated industrial populations open with the occupations of the 1851 census. One person in thirty lives in a farm household, as farmers were 3.3% of the occupied, and `landless_share` changes that. Every other household opens with a home and an employer. Firms are sized so that mining, textiles, clothing, building, metalwork, furnishing and transport take their census shares of the workers outside farming. About a third of people are children. Farm households move to paid work when it pays for food, fuel, rent and the move.

**Work**

- Each day firms post wages and open jobs. Workers take jobs they can reach.
- Firms raise wages when jobs stay unfilled and cut them when orders are weak.
- Hires last 14 days, or 30 for miners. Landless farm workers sign for a year. Plot holders work by the day.
- Workers tire from long hours.
- Scenarios can add income tax, payroll charges, wage bargaining and strikes.

**Farming and food**

- Farms grow grain, flax, cotton and dye. The year has seasons, weather and one harvest, from 28 September to 27 October.
- Wheat farms also harvest fodder for horses, oats and beans from the barley course of the Norfolk rotation: one kilogram for every kilogram of wheat. They sell it to grain dealers at two-thirds of their wheat price, roughly what oats cost by weight around 1850, and grain dealers sell it on to carters. Dealers open with a season's stock of fodder sized to what the carting fleet eats. At the next harvest, farms feed any of last year's fodder still unsold to their own livestock.
- A hired wheat farm worker grows 20 kg of wheat a day, about what an English farm worker produced around 1850 with all farm output counted as wheat, so growing the country's bread takes about a twelfth of its workers in season. A farm household's worker grows 10 kg a day on its own land. Wheat farms are sized for two daily rations a head, the diet a household on a wage buys. Farm households open with as much land as their workers can till, and expanding wheat farms take that land over.
- Mills turn grain into flour. Bakeries turn flour into bread. Farmers bake at home.
- Cold days raise the need for coal and wood.

**Industry**

| Made | From |
| --- | --- |
| Grain, iron, coal, flax, wood, cotton, dye | Land and mines |
| Fodder | Wheat farms, as a by-product |
| Flour | Grain |
| Bread | Flour |
| Steel | Iron and coal |
| Linen | Flax |
| Cloth | Cotton and dye |
| Clothes | Cloth and linen |
| Tools | Iron and wood |
| Furniture | Wood and tools |
| Glass | Coal |
| Construction | Wood and tools |
| Housing | Construction |
| Locomotives | Steel and tools |
| Railway (track and rail service) | Crews, with coal, steel and locomotives |
| Luxury clothes | Clothes and dye |
| Luxury furniture | Furniture and glass |

- Firms are built from production units, such as an oven, a colliery or a windmill, each with its own crew. They plan shifts from their orders, stock and cash. A shift is the trade's working day around 1850, from 10 hours in building to 14 in shops and bakehouses.
- Each industry has one recipe per building and day, in abstract units, with its inputs sized to what they cost Britain's 1850 industries as a share of output: ore and coal for iron, cotton and dyes for cloth, cloth and linen for clothes, timber for furniture and building.
- Every unit has a weight and a packed volume: it weighs what its opening price bought at 1850 prices. A unit of coal weighs 16 kg, a unit of cloth 2.5 kg (about a 25-yard piece) and a unit of raw cotton 10 g.
- Firms expand by adding units when demand outgrows them, as many as their cash can build. Each unit needs a building and machines (counted in tools) sized by its production method, and a firm runs a better method only once it has bought the machines. Not every owner wants to grow: by default 29.8% of small-business owners and 46.0% of industrial owners expand, after the 1851–61 careers of English and Welsh proprietors.
- Firms can adopt better methods such as steam milling, the Bessemer process and power looms.
- Scenarios can add research labs, equipment that wears out and natural resources that run down.

**Trade and transport**

- Households shop at stores. Stores buy from distributors or straight from producers. Grain dealers buy wheat from farms and sell it to mills.
- Buyers compare nearby sellers by delivered price. Sellers move their prices with stock and orders. Stores and distributors price by what sells, with no markup on what they paid: they raise prices when orders go unfilled, cut them when stock piles up, and never pay more for stock than their own selling price minus handling.
- Warehouses and shops hold a limited amount, sized from their opening stock plus 25% spare, with bulky goods such as grain and wood taking more room than tools or iron. Merchants build more space one unit at a time when they run out, and pay yearly repairs on their buildings.
- Firms remember good suppliers. Brokers connect buyers with distant suppliers for a commission.
- Firms budget like the railways' double-account system of the 1860s: running costs come out of revenue before anything is spent on new works. A firm's cash first covers the inputs it needs to keep working, such as feed for its cart horses, and only what is left is shared among stock and construction materials in proportion to their cost. Households share their cash by cost.
- Merchants learn demand from orders. When they held enough stock to fill the orders they missed, every order counts. When they ran short, they count at most twice what they sold plus one, because a buyer turned away may have ordered from several sellers.
- Goods travel by road cart, and each cart's horse eats 7 kg of fodder a working day. A carter takes one cart-load a day's journey in a working day: a ton, or 40 cubic feet of bulky goods, so a cart takes 850 kg of loose coal but only 250 kg of raw cotton. Rail wagons hold 4½ tons or 271 cubic feet, and a level of track carries one average goods train of 1849 a day. Railway companies run the carts and set their own fares, hiring more crews when freight is left waiting, and farm households with spare time and their own fodder carry what remains. Shippers bid for carts with what each waiting load is worth to them at its destination, per cart-load and day: a merchant's selling price, a producer's revenue from the output it makes with the goods, or a carter's fare per kilogram of horse feed. Carters take the highest bids first and do not carry a load for less than their own fare. Railways also lay track and carry freight when rail is faster and cheaper.

**Property, ownership and finance**

- Landlords rent out homes, opening with 47 empty homes per 1,000 occupied as in the 1851 census. Households rent from any landlord within an hour's commute of their job, cheapest first, and lose their home when they fall behind on rent. Construction firms build housing and business expansions. A unit of construction is a builder's day, buildings take as many builder-days as they did around 1850, and every building needs yearly repairs.
- Construction and carting are labor services that work the same way: providers raise their price when they turn work away and cut it when work goes idle, and clients value each service at its going price. Landlords set rent by the same rule, and those willing to expand build for the tenants they turn away.
- Households start firms, own shares and receive a share of each day's profit as dividends. Every household wants cloth, linen, clothes, furniture and glass for each member and replaces what wears out once it has cash beyond a month of food and rent, so poorer households wait for lower prices or higher pay. Households with more spare cash, mostly firm owners, buy luxury clothes and furniture. Firms grow, go dormant and close. Every firm pays rent for each building unit it occupies.
- Estates pass to children or neighbours. Companies and entrepreneurs can buy businesses.
- Generated industrial scenarios open with a poor law, set by `poor_law`. Each day it tops up every landless household that is short of a week's bread, and of a week's fuel in frost, counting the cash and stores it already holds. The money is a poor rate on firms, shared out by the cash each holds beyond its running costs. If firms cannot cover it, every claim is cut in the same proportion.
- In frost a household short of cash splits it between bread and fuel instead of buying bread first.
- Scenarios can add banks, loans with interest, and a support fund for poor households.

**One day**

Each simulated day runs the same nine phases:

1. **Opening.** Deliveries due today arrive. Daily counters start from zero.
2. **Observation.** Households are counted: who can work and who depends on them.
3. **Proposal.** Firms plan production, set wages and post jobs. Carriers quote transport.
4. **Commitment.** The labor market matches workers to jobs.
5. **Work and payment.** People work and get paid. Firms pay rent and the poor rate, and relief is paid out. Railways run.
6. **Provision and purchase.** Firms buy inputs. Households buy bread, fuel and other goods. Freight is booked and hauled.
7. **Physical close.** Production finishes. Households eat and heat their homes. Deaths are recorded.
8. **Accounts and decisions.** Books are updated, prices move and dividends are paid.
9. **Audit.** Cash and goods are checked. The day is saved. Births, new firms and moves take effect.

The codebase guide lists the exact rules in its [model reference](CODEBASE.md#model-reference).

## Crates

The workspace is split into layers. Each crate depends only on crates listed above it.

| Crate | What it holds |
| --- | --- |
| `bad_econ_domain` | Scenarios, state, goods, checkpoints and observations. Plain Rust with no GPU code. |
| `bad_econ_compute` | The GPU device, kernel launching, parallel building blocks and audited snapshots. |
| `bad_econ_analytics` | A separate input-output solver behind the `analyze` command. |
| `bad_econ_world` | The `World` that every subsystem shares, the `Subsystem` trait and the transport contract. |
| `bad_econ_cartage` | Road transport: tariffs, cart crews and carter dispatch. |
| `bad_econ_freight` | Rail transport: networks, routes, crews and capacity booking. |
| `bad_econ_routing` | Combines road and rail and picks the best route for each delivery. |
| `bad_econ_agents` | What households and firms do on their own: food, heating, production and property. |
| `bad_econ_markets` | How they meet: assignment, orders, pricing, settlement, jobs, shopping and moving. |
| `bad_econ_economy` | The economy subsystem: the daily phases and market rounds. |
| `bad_econ_demography` | Births, aging and deaths. |
| `bad_econ_enterprise` | Firm formation, ownership, dividends, inheritance and acquisitions. |
| `bad_econ_finance` | Banks, loans and household support. |
| `bad_econ_research` | Research projects, equipment wear, natural stocks and strikes. |
| `bad_econ_simulation` | The `Simulation` that owns the world, runs each day and reports results. |
| `bad_econ_viewer` | The Bevy viewer. |
| `bad_econ` | The command-line program, examples and integration tests. |

## Test

Tests run on the GPU, one at a time.

```sh
cargo gpu-fast
cargo gpu-full
cargo gpu-tests
```

- `gpu-fast` runs six smoke tests.
- `gpu-full` runs every test in the workspace, including the viewer tests.
- `gpu-tests` runs the same tests split across four parallel shards and reports any test that failed or did not run.

Golden tests compare each day's state hash with the files in [`tests/golden/`](tests/golden/). After an intended change to the model, rewrite them with `BAD_ECON_BLESS=1`.

To measure speed:

```sh
cargo run --release -- benchmark --sizes 100000,1000000 --days 10
cargo gpu-10m --output target/gpu-10m.json
```

`benchmark` reports startup time and the median and slowest day. `gpu-10m` runs 10 million people for 60 days and checks the final state against a second run. See [testing and benchmarks](CODEBASE.md#testing-and-benchmarks) for the rest.
