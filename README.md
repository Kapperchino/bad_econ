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
| `--labor NAME` | `individual` keeps workers out of unions, which generated industrial economies allow by default. `unions` adds them to a scenario file that has no `labor` section, if it has an industrial economy with household production and posted wages. |
| `--scenario PATH` | Load a scenario file, such as one from [`scenarios/`](scenarios/). |
| `--worker-cohort-size N`, `--farmer-cohort-size N` | Set how many people share one starting cohort. Both default to 10 and accept 10 through 100. |
| `--law NAME=SETTING` | Enact a statute at launch, such as `--law income_tax=120`. Repeat it for more statutes. See [Policy](#policy). |

```sh
cargo run --release --features viewer -- view --people 100000 --seed 7
cargo run --release --features viewer -- view --scenario scenarios/railway.json
cargo run --release --features viewer -- view --labor individual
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

- Pick a register along the top: **Overview**, **Market**, **Industry**, **Population**, **Finance**, **Companies** or **Parliament**.
- Change **Time range** to update every chart.
- Hover over a plot to mark the same day on every chart.
- Open a chart to see exact values. Click a legend entry to isolate that series.
- The regional survey shows where open sites cluster. Select **Bread shortage** to see unmet demand in each survey square.
- Click a firm on the regional map to inspect its accounts.
- **Companies** ranks businesses by worker capacity or daily cash profit. **Inspect site** shows one facility's accounts and its owner's stubbornness.
- **Parliament** has a slider for every statute in [Policy](#policy) and shows the public funds. A change takes effect from the next day while the run continues. **Restore launch law** returns to the scenario's own law. The **Treasury** chart under **Finance** follows the public funds over time.
- **Compare seed** overlays a second run, under the law in force when you press it.
- The viewer follows your system appearance. The **Dark mode** switch in the footer overrides it for the session.

To run without a window, save results, or resume from a checkpoint, see the commands that `cargo run --release -- --help` lists.

## Look inside a run

When a day fails, `run` replays it and prints which rule raised the fault and at which row. To look at any day yourself, record it with `debug`. It takes the same scenario options as `run`:

```sh
cargo run --release -- tables
cargo run --release -- debug --skip 6 --days 1 --watch Actor::cash@17
cargo run --release -- debug --skip 6 --timeline day.json
cargo run --release -- debug --skip 6 --contents --recording here.json
cargo run --release -- compare here.json there.json
```

| Option | Purpose |
| --- | --- |
| `--skip N`, `--days N` | Run N days at full speed, then record the next N. |
| `--watch PLACE` | Print every change to `Table::column@row`, `Table::column[key]@row` or `Table@row`, and the system that made it. Repeat it for more places. `tables` lists the names. |
| `--timeline FILE` | Time each launch on the GPU and save a timeline for [Perfetto](https://ui.perfetto.dev). |
| `--contents` | Fingerprint what each launch writes. `compare` then finds the first stage where two recordings differ, for example one from a Mac and one from a PC. |
| `--recording FILE` | Save everything as JSON. |

[When something goes wrong](#write-your-own-simulation) describes the same tools for your own simulations.

## Simulations

Every run starts from a scenario: a seed, a map, a population and a set of firms. You can generate one from a few options or write one as a JSON file. There are two economies. `industrial` is the default and uses all 22 goods. `agrarian` is a simpler food economy.

**People**

- People are grouped into cohorts. A cohort shares a budget, an inventory, a location and an employer.
- People age, have children and form new households. They die of natural causes, dangerous work, hunger and cold, and of violence where workers are organized.
- Households buy bread and heating fuel first, then clothes, furniture and other goods.
- Generated industrial populations open with the occupations of the 1851 census. One person in thirty lives in a farm household, as farmers were 3.3% of the occupied, and `landless_share` changes that. Every other household opens with a home and an employer. Firms are sized so that mining, textiles, clothing, building, metalwork, furnishing and transport take their census shares of the workers outside farming. About a third of people are children. Farm households move to paid work when it pays for food, fuel, rent and the move.

**Work**

- Each day firms post wages and open jobs. Workers take jobs they can reach.
- Firms raise wages when jobs stay unfilled and cut them when orders are weak.
- Hires last 14 days, or 30 for miners. Landless farm workers sign for a year. Plot holders work by the day.
- Workers tire from long hours.
- Scenarios can add income tax, payroll charges, wage bargaining and single households that strike at set odds.

**Unions and strikes**

Generated industrial scenarios run these rules with default settings, and `--labor individual` turns them off. A scenario file sets them in its `labor` section. Without one, workers stay unorganized and nothing below happens.

- Every worker carries a grievance from 0 to 1,000. It grows when pay falls short of 1.6 times the household's bread bill, when the worker is tired and when the workplace is worn out or unsafe, and it settles over about a week.
- Aggrieved workers join the union at their workplace. They join faster as more of their workmates belong and slower when they are intimidated. Members keep their card when they change jobs, so unions spread from firm to firm.
- Members pay dues into the firm's strike fund while they have a week's bread in hand, until the fund could feed them for 60 days. If the union dies out or the firm closes, the owner pockets the fund. British unions could not recover stolen funds at law before 1871.
- Once half the workers belong and their grievance reaches 350, the union asks for 10% more pay. The owner signs or the members walk out. A union does not strike a firm that has no work planned.
- Strikers do no paid work, live on savings and strike pay, and get no poor relief or unemployment benefit. A household that can no longer buy a day's bread goes back to work.
- The owner weighs the raise over a 90-day agreement against the shifts being lost. A tolerant owner knows how long the workers can hold out, and may sign at once. A hostile one expects a strike to last as long again as it already has, and so signs only if the strikers hold out long enough. Agreed pay is a floor until the agreement ends.
- Almost every owner, 99 in 100, is hostile. They plant informers, who get members dismissed and blacklisted from all hired work for about a month. The `union_protection` statute is the chance that the law stops each of these dismissals (see [Policy](#policy)). During a strike they hire strikebreakers by the day. Union members never cross a picket line, but workers outside the union do, and each shift they fill lets the owner hold out longer. Tolerant owners shut the gates instead.
- Two owners in five are ruthless, and have union members killed when the union is strong enough to win and the killing looks likely to pay. The owner sets the cost of the raise against the risk of being caught, which is priced at ten years of a worker's pay plus compensation. The police side with the owners, so by default only about one killing in twenty is solved. The `labor_protection` statute makes them pursue the owner instead (see [Policy](#policy)). The risk also rises with the share of workers in the union who might talk, and with earlier killings.
- An unsolved murder frightens workers out of the union. A solved one hangs the owner, pays the bereaved a year's wages from the firm's cash, outrages the workforce and forces the firm to sign.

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

- Firms are built from production units, such as an oven, a colliery or a windmill, each with its own crew. They plan shifts from their orders, stock and cash. A shift is the trade's working day around 1850, from 10 hours in building to 14 in shops and bakehouses. Each business also keeps the opening hours of its trade, from 10 hours for builders to day and night for ironworks (see [Policy](#policy)).
- Each industry has one recipe per building and day, in abstract units, with its inputs sized to what they cost Britain's 1850 industries as a share of output: ore and coal for iron, cotton and dyes for cloth, cloth and linen for clothes, timber for furniture and building.
- Every unit has a weight and a packed volume: it weighs what its opening price bought at 1850 prices. A unit of coal weighs 16 kg, a unit of cloth 2.5 kg (about a 25-yard piece) and a unit of raw cotton 10 g.
- Firms expand by adding units when demand outgrows them, as many as their cash can build. Each unit needs a building and machines (counted in tools) sized by its production method, and a firm runs a better method only once it has bought the machines. Not every owner wants to grow: by default 29.8% of small-business owners and 46.0% of industrial owners expand, after the 1851–61 careers of English and Welsh proprietors.
- Firms can adopt better methods such as steam milling, the Bessemer process and power looms.
- Scenarios can add research labs, equipment that wears out and natural resources that run down.

**Trade and transport**

- Households shop at stores. Stores buy from distributors or straight from producers. Grain dealers buy wheat from farms and sell it to mills.
- Buyers compare nearby sellers by delivered price. Sellers move their prices with stock and orders. Stores and distributors price by what sells, with no markup on what they paid: they raise prices when orders go unfilled, cut them when stock piles up, and never pay more for stock than their own selling price minus handling. An empty shelf moves toward the cheapest nearby dealer or the cost of restocking, whichever is higher, and grows dearer while buyers are turned away and the goods on the way cannot serve them. A buyer who finds every shop in reach bare asks at one of them, picked at random, so a shortage shows at all the empty shops and no order counts twice. Every merchant checks its rivals' prices once a week, for every good.
- Warehouses and shops hold a limited amount, sized from their opening stock plus 25% spare, with bulky goods such as grain and wood taking more room than tools or iron. Merchants build more space one unit at a time when they run out, and pay yearly repairs on their buildings.
- Firms remember good suppliers. Brokers connect buyers with distant suppliers for a commission.
- Foreign buyers order cloth, iron and coal from distributors, so every generated industrial town opens with a distributor for each of them.
- Firms budget like the railways' double-account system of the 1860s: running costs come out of revenue before anything is spent on new works. A firm's cash first covers the inputs it needs to keep working, such as feed for its cart horses, and only what is left is shared among stock and construction materials in proportion to their cost. Households share their cash by cost.
- Merchants learn demand from orders. When they held enough stock to fill the orders they missed, every order counts. When they ran short, they count what they sold plus one day's share of the orders they missed, because a buyer with empty shelves orders several days' worth at once and asks again the next day.
- Goods travel by road cart, and each cart's horse eats 7 kg of fodder a working day. A carter takes one cart-load a day's journey in a working day: a ton, or 40 cubic feet of bulky goods, so a cart takes 850 kg of loose coal but only 250 kg of raw cotton. Rail wagons hold 4½ tons or 271 cubic feet, and a level of track carries one average goods train of 1849 a day. Railway companies run the carts and set their own fares, hiring more crews when freight is left waiting, and farm households with spare time and their own fodder carry what remains. Shippers bid for carts with what each waiting load is worth to them at its destination, per cart-load and day: a merchant's selling price, a producer's revenue from the output it makes with the goods, or a carter's fare per kilogram of horse feed. Carters take the highest bids first and do not carry a load for less than their own fare. A buyer budgets for delivery at the going fare and sets that money aside when it orders. The carter's price comes out of it first, then out of the buyer's cash, and what is left goes back to the buyer. Railways also lay track and carry freight when rail is faster and cheaper.

**Property, ownership and finance**

- Landlords rent out homes, opening with 47 empty homes per 1,000 occupied as in the 1851 census. Households rent from any landlord within an hour's commute of their job, cheapest first, and lose their home when they fall behind on rent. Construction firms build housing and business expansions. A unit of construction is a builder's day, buildings take as many builder-days as they did around 1850, and every building needs yearly repairs.
- Construction and carting are labor services that work the same way: providers raise their price when they turn work away and cut it when work goes idle, and clients value each service at its going price. Landlords set rent by the same rule, and those willing to expand build for the tenants they turn away.
- Nobody knows the whole map. Each town keeps its own news: who sells each good and at what price, which goods people ask for that nobody there makes, and when it was last heard. A town hears about another only when one of its firms buys from or sells to a firm there that day, so news travels with trade, arrives late and never reaches a town that trades with nobody. News that is not confirmed fades over 30 days.
- What people hear depends on what they do. Those who work for a shop or dealer, and those who carry goods, hear all of their town's news, including what came from other towns. Everyone else sees what is on sale in their own town today, and judges what people go without from their own wants and four neighbours.
- News can be bought. A household about to weigh up founding a firm goes to the cheapest open broker in its town within reach of home, pays for a quarter of an hour of the broker's time plus the broker's margin, and then hears all of the town's news as a shop worker would. Where there is no broker, it has to do without.
- A household with savings can found a firm. It looks at up to 32 firms close to home, or close to a seller elsewhere it has heard of, and then copies a works that turns customers away, opens a shop or warehouse for goods it saw in stock, or starts a trade that people ask for and nobody there is in. It reckons with the prices it heard, including those of makers who have sold out, and never sees another firm's books, so it can be late, wrong or one of several with the same idea. It must know where to buy its inputs, and must either know a toolmaker or own the tools.
- Some farm families make a little wood and a few tools of their own, as they did before there were works to buy from. It is separate from the farm's crop: a family whose farm stands on woodland gives up to half a day a week of its spare time to each of two recipes, felling timber, and making tools from its own timber. The work pays about a labourer's wage. The farm keeps what it needs, sells the rest, and makes no more until that is gone. It asks more when it sells out and less when nobody buys. A town still counts as lacking a trade when only its farms make the good.
- Only builders build. The founder of a building firm puts up its workshop in the family's spare hours, and every other firm has to hire a builder and waits until one takes the work. In farming towns a founder who has heard of no toolmaker brings the family's own tools. A firm takes no orders until it opens.
- Households own shares and receive a share of each day's profit as dividends. Every household wants cloth, linen, clothes, furniture and glass for each member and replaces what wears out once it has cash beyond a month of food and rent, so poorer households wait for lower prices or higher pay. Households with more spare cash, mostly firm owners, buy luxury clothes and furniture. Firms grow, go dormant and close. Every firm pays rent for each building unit it occupies.
- Estates pass to children or neighbours. Companies and entrepreneurs can buy businesses.
- Generated industrial scenarios open with the poor law of 1834: seven days of poor relief and a full poor rate (see [Policy](#policy)). Each day it tops up every landless household that is short of a week's bread, and of a week's fuel in frost, counting the cash and stores it already holds. Fuel is priced at what the household's own store asks that day. When the public funds cannot pay, the shortfall is a poor rate on firms, shared out by the cash each holds beyond its running costs. If firms cannot cover it, every claim is cut in the same proportion.
- In frost a household short of cash splits it between bread and fuel instead of buying bread first.
- Scenarios can add banks, loans with interest, and a support fund for poor households.

**Policy**

The law is a set of statutes. Each one is a sliding scale with a customary setting, which leaves the economy exactly as it runs without the statute. A scenario sets its starting law in a `legislation` block, and any statute it leaves out keeps its customary setting:

```json
"legislation": { "income_tax": 120, "pensions": 400, "healthcare": 500 }
```

The law can change while the simulation runs, from **Parliament** in the viewer or with `SimulationCommand::Enact`. A change takes effect at the next day boundary and is saved in checkpoints, so a restored run continues under the same law.

| Statute | Setting | Customary | Effect |
| --- | --- | --- | --- |
| `minimum_wage` | 0–40 per minute | 0 | Firms may not post a lower wage. Firms that cannot fund it hire fewer workers. Negotiated wages respect it too. |
| `workday_limit` | 360–840 minutes | 840 (14 hours) | Longest day an employer may ask of one person. It binds firms, shops, railways and medical officers, but not households working for themselves. |
| `child_labor` | 8–18 years | 15 | The age from which people may take paid work. Below 15 a share of each cohort's children joins the workforce, above it a share of its young adults leaves. |
| `labor_protection` | 0–900 ‰ | 0 | The safety standard. Firms below it fit guards with a tool when they hold one, which cuts deaths at work. Where workers can form unions it also adds to the chance that the killing of a union member is solved, which deters owners from ordering one. |
| `union_protection` | 0–1000 ‰ | 0 | The chance each day that a firm's workers are organised. Organised firms cannot cut wages, and grant a raise when they hold a month's spare payroll. Where workers can form unions it helps only firms that have union members, and also shields those members from dismissal. |
| `income_tax` | 0–500 ‰ | 0 | Share of each day's wages paid into the public funds. |
| `corporate_tax` | 0–500 ‰ | 0 | Share of each firm's daily profit paid into the public funds before dividends. |
| `poor_rate` | 0–1000 ‰ | 0 | Most of its spare cash a firm can be rated in a day to cover claims the public funds cannot pay. |
| `poor_relief` | 0–28 days | 0 | Days of bread, and fuel in frost, guaranteed to landless households. |
| `income_floor` | 0–2000 a head | 0 | Daily income per head every household is topped up to, after income tax. |
| `pensions` | 0–2000 a head | 0 | Daily pension for each member past retirement age. |
| `unemployment_benefit` | 0–6000 a head | 0 | Daily benefit for each worker without paid work, land or a business. |
| `healthcare` | 0–1000 ‰ | 0 | Share of the population under public medical officers. Full care takes 10 minutes of an officer's time a head each day and halves deaths from illness. |

Taxes and rates fill one public fund, held in the accounts of those who paid. Each day, after wages, the fund first pays the medical officers. Every household's claims are then added up across poor relief, the income floor, pensions and unemployment benefit, and the fund pays what it can. The poor rate covers what is left, up to its share of each firm's spare cash. If the claims are still not covered, each is cut in the same proportion. All of it is audited with the rest of the money: what was raised must equal the benefits and public wages paid plus what is left in the fund.

Medical care is work, so it takes people out of the labour market. Each morning the parish works out how many officers the covered population needs, at a practice day of 10 hours or the legal limit, and how many it can pay from the fund, the day's expected income tax and the rates. It fills vacancies from the unemployed and from workers who earn no more than the post pays, and dismisses officers when coverage or money falls. Officers earn the average wage of the day before tax, get tired, need food and run their own risk of dying at work. They are paid only for the minutes the fund can cover, and a household's protection from illness follows the minutes of care it received. With no taxes or rates to pay for it, the statute appoints nobody. Officers pay income tax, but the separate payroll-tax scheme does not cover them.

Nobody works more than 14 hours a day under any law. The ceiling covers all of a person's work together: paid shifts, farm and home work, carting, medical duty and research. Travel to work is not counted. A recipe that takes longer than 14 hours is split between shifts.

A lower limit on the working day shortens shifts and leaves the technology alone. A batch still takes the same labour and inputs. When a shift's hours run out, the next shift takes over the unfinished work, as long as the business is still open. Each person works one shift a day. How many shifts fit depends on the hours the trade kept around 1851:

| Trade | Open each day | Evidence |
| --- | --- | --- |
| Ironworks, steelworks | 24 hours | Forges and rolling mills worked "night and day, in relays" of 12 hours ([Children's Employment Commission, 1864–65][day]). |
| Glassworks | 24 hours | "The system of 6 hours' relays is in force" ([same, 1865][day]). |
| Corn mills | 24 hours | Local mill histories describe windmills grinding whenever the wind blew and steam mills running through the night; no period figures found. Their weekly output still limits them. |
| Railways | 24 hours | Drivers averaged 14 to 16½ hours in the 24 ([Commons, 1862][rail]). Running through the night is assumed. |
| Bakehouses | 18 hours | Work began at 11 p.m. and ran to about 4 p.m. the next day, "upwards of eighteen hours" on average ([Chambers's Journal, 1848][bakers]). |
| Needlework | 16 hours | Needlewomen worked 15, 16 and up to 18 hours ([1863][day]). |
| Shops | 15 hours | London fish and poultry shops averaged 15 hours ([1863][day]). Drapers often closed earlier. |
| Collieries | 12 hours | A pit's day "seldom exceeds twelve hours", and night work was "now very rare" ([Lords, 1842][pits]). |
| Textile mills, engineering | 10½ hours | The Factory Act of 1850 fixed the day for women and young persons between 6 a.m. and 6 p.m. less meals, and ended their relays ([Factory Acts][day]). Steelmakers' day departments kept the same 6 to 6. |
| Building | 10 hours | London's building trades had won a ten-hour day in 1834 ([builders' strike of 1859][builders]). |
| Farms, warehouses, woodworking | The trade's own shift | No evidence found of longer hours. |

[day]: https://www.marxists.org/archive/marx/works/1867-c1/ch10.htm
[rail]: https://api.parliament.uk/historic-hansard/commons/1862/jul/22/committee-moved-for
[bakers]: https://www.victorianlondon.org/professions/bakers.htm
[pits]: https://api.parliament.uk/historic-hansard/lords/1842/jun/24/mines-and-collieries
[builders]: https://en.wikipedia.org/wiki/London_builders%27_strike_(1859)

A business runs the number of turns that comes closest to filling its day, and shortens them if they would not all fit. Under an 8-hour law an ironworks goes from two turns to three and a colliery to two of 6 hours, so both can make as much as before with more people. A textile mill has room for one 8-hour shift, so it shuts with work on the looms and takes it up in the morning. Crews already count every turn a works ran in 1851, so at the 14-hour setting these hours change nothing for the recipes of 1851. If a firm cannot find or pay the next shift, the work waits for the first one that can be staffed. Unfinished work is kept in minutes, so no labour is lost or created when the law changes. Daily pay falls with the hours, because wages are paid by the minute.

Tariffs are not a statute yet, because the economy has no imports for a tariff to tax.

To add a statute, add a variant to `Statute` in [`crates/domain/src/legislation.rs`](crates/domain/src/legislation.rs) with its scale, chapter, title and summary. Scenario files, checkpoints, `--law` and the **Parliament** slider pick it up without further changes. Kernels read the setting with `config.statutes.setting(Statute::Name)`, which costs no recompilation when the law changes.

**One day**

Each simulated day runs the same nine phases:

1. **Opening.** A newly enacted law comes into force. Medical officers are appointed or dismissed. Deliveries due today arrive. Daily counters start from zero.
2. **Observation.** Households are counted: who can work and who depends on them. Unions and owners make their moves.
3. **Proposal.** Firms plan production, set wages and post jobs. Carriers quote transport.
4. **Commitment.** The labor market matches workers to jobs.
5. **Work and payment.** People work and get paid. Firms pay rent. Income tax is collected, and the public funds and the poor rate pay medical officers, relief and benefits. Railways run.
6. **Provision and purchase.** Firms buy inputs. Households buy bread, fuel and other goods. Freight is booked and hauled.
7. **Physical close.** Production finishes. Households eat and heat their homes. Deaths are recorded.
8. **Accounts and decisions.** Books are updated, prices move and dividends are paid.
9. **Audit.** Cash and goods are checked. The day is saved. Births, new firms and moves take effect.

## Write your own simulation

The engine underneath the economy runs any simulation made of tables of rows. You say what one row does in one step, in ordinary Rust. The engine turns that into GPU programs, runs them over every row at once and keeps them fast. You never deal with buffers, threads, workgroups or memory layout.

This is a whole epidemic. A million people wander, infect whoever is near and recover:

```rust
use bad_econ_core::prelude::*;

#[states]
pub enum Health {
    Susceptible,
    Sick,
    Immune,
}

#[table]
pub struct Person {
    #[sight(1.0)]
    position: Vec2,
    health: Health,
    days_left: u32,
}

#[parameters]
pub struct Disease {
    contagion: f32,
    lasting: u32,
}

#[system(over = Person)]
fn catch(
    mut person: PersonRow,
    people: Persons,
    near: Near<person::position>,
    draw: Draw<Exposure>,
    disease: Disease,
) {
    match person.health() {
        Health::Susceptible => {
            let mut spared = 1.0f32;
            for other in near.within(person.position(), 1.0) {
                if people.at(other.id).health() == Health::Sick {
                    spared *= 1.0 - disease.contagion;
                }
            }
            if draw.unit(0) > spared {
                person.set_health(Health::Sick);
                person.set_days_left(disease.lasting);
            }
        }
        Health::Sick => {
            person.sub_days_left(1);
            if person.days_left() == 0 {
                person.set_health(Health::Immune);
            }
        }
        Health::Immune => {}
    }
}
```

```rust
let mut builder = WorldBuilder::default();
builder
    .parameters(Disease { contagion: 0.05, lasting: 14 })
    .populate::<Person>(1_000_000, |people, row| people.set_position(row, home(row)))
    .step(wander)
    .step(catch);
let mut world = builder.open(7)?;
world.run(365)?;
let people = world.read::<Person>()?;
```

Four complete programs are in [`crates/core/examples`](crates/core/examples). Each takes a size as its argument:

```sh
cargo run --release -p bad_econ_core --example flock -- 1000000
cargo run --release -p bad_econ_core --example epidemic -- 1000000
cargo run --release -p bad_econ_core --example life -- 4096
cargo run --release -p bad_econ_core --example savanna -- 1000
```

On an Apple M5 Pro these run about 300 steps a second for a million birds, 330 days a second for a million people, 900 steps a second for a 4096 by 4096 board and 460 days a second for a savanna of a million patches.

**Rules of a step**

- Steps run as if one after another, in the order you add them.
- Within a step every row acts at the same moment. `people.at(other)` shows other rows as they were before the step, and `person` shows your own row with the changes you have made to it so far.
- A row sets only its own columns. To reach other rows, take a `Give` or a `Claim`. Both settle once every row has acted. If you know that no other row wants the same one, [change it directly](#rows-of-other-tables).
- The same seed gives the same result on the same GPU. Whole numbers are exact. Sums of decimals can differ in the last digit between GPUs.

**Columns** hold `u32`, `u64`, `i32`, `f32`, `bool`, `Vec2`, `Vec3`, a `#[states]` enum, or a link to another row with `Ref<T>` and `Option<Ref<T>>`.

**What a system can ask for**

| Parameter | What it gives |
| --- | --- |
| `PersonRow` | The row the system runs for. Take it as `mut` to change it. |
| `Persons` | Every row of a table: the table's name with an `s`. |
| `Near<person::position>` | Rows within a distance. The column needs `#[sight(..)]` with the distance rows usually look. Longer searches stay correct but run slower. |
| `Overall<person::wealth>` | The sum, mean, least and most of a column. |
| `Census<person::health>` | How many rows are in each state. |
| `Partition<person::employer>` | The rows that link to a given row. |
| `Give<sheep::harm>` | Adds to a column of any other rows: `harm.give(id, 3)`, as often as you like. Works for whole numbers, decimals, vectors and flags. |
| `Claim<sheep::hunter>` | Asks for another row: `hunter.claim(id)`. One claimant wins, drawn fairly, and its link is in the column for the next step. Rows nobody claimed hold none. |
| A `#[parameters]` struct | Settings. `world.tune(..)` changes them between runs without recompiling. |
| `Draw<Purpose>`, `Clock` | Repeatable random numbers, and the day. |

**Births and deaths.** A system that emits `Despawn` removes rows, and a system that emits a record founds one row for each:

```rust
builder
    .despawn::<Sheep>(fall)
    .spawn::<Sheep, _, _>(breed_sheep, raise_lamb);
```

Both happen at the end of the day. Links to removed rows are cleared. [`savanna.rs`](crates/core/examples/savanna.rs) shows grazing, hunting, breeding and dying together.

When many rows want a limited amount, such as orders for a shop's stock, emit a `#[record]` and let a `Pipeline` share it out with `allocate`.

**Rules in several passes.** Some rules need one group of rows to finish before the next begins: people write orders, then shops add them up. A `Series` runs systems in turn and passes on what they collect.

```rust
struct Orders;
impl List for Orders {
    type Row = Order;
}

struct Sales;
impl Tally for Sales {
    type By = Shop;
}

#[system(over = Person)]
fn order(person: PersonRow, mut orders: Listing<Orders>) {
    if person.hungry() {
        orders.list(Order { shop: person.shop(), loaves: 2 });
    }
}

#[system(over = Listed<Orders>)]
fn ring_up(id: RowId, orders: Listed<Orders>, mut sales: Post<Sales>) {
    if orders.holds(id.row) {
        let order = orders.at(id.row);
        sales.post(order.shop.row(), order.loaves, 1);
    }
}

#[system(over = Shop)]
fn bake(mut shop: ShopRow, sales: Sums<Sales>) {
    shop.set_ordered(sales.first(shop.id().row()));
}

builder.schedule().stage("bread", Series::of(order).then(ring_up).then(bake));
```

| Collect with | Read with | What it holds |
| --- | --- | --- |
| `Listing<L>` | `Listed<L>` | At most one record from each row. `over = Listed<L>` runs a system for every record. |
| `ListMany<L>` | `Listed<L>` | Any number of records from each row. |
| `Post<T>`, `PostEach<T, L>` | `Sums<T>` | Two sums for every row of another table. |
| `Fill<S>` | `Columns<S>` | Totals over all rows. |
| `Enter<R>` | `Shares<R>` | Running totals, for splitting an amount in proportion. |

When ordinary Rust has to decide something between the passes, use a `Play` instead. It runs systems straight away and hands you the lists, so you can pass them to a market operator such as `Ladder` and continue with the result. The economy's [road haulage](crates/cartage/src/haulage.rs) is a complete example.

When the same rules run for several groups, such as one market for each good, give each its own `Play` and write `Play::together(&plays).run(rule)`. The engine runs them in one GPU launch when the rule only fills lists and totals, and one after another when it changes tables. If you know every play changes different rows, `run_apart` allows one launch there too.

If a single row has a lot to do, add `lanes = Workgroup` and take a `Group`. `group.split(first, last)` shares the loop between several workers, and `group.sum(..)` brings their parts together.

For boards and fields, open the table with `lattice` instead of `populate`. `cells.around(id)` then visits the eight neighbours, `cells.adjacent(id)` the four that share an edge, and `cells.beside(id, right, down)` any other. `cells.cell(x, y)` finds the cell at a place. Edges wrap around.

**Driving a day yourself.** `world.run(days)` is enough when every step is a rule. Some programs also have to think between steps: read a few numbers, ask the user, decide who moves in. Such a program keeps the `World` in a type of its own and runs the day phase by phase:

```rust
struct Town {
    world: World,
}

impl Driver for Town {
    fn world(&self) -> &World {
        &self.world
    }
}

let mut schedule = Schedule::<Town>::default();
schedule
    .phases(["work", "evening"])
    .stage("earn", earn)
    .during("work")
    .stage("feast", feast)
    .during("evening");
let schedule = schedule.compile(&town.world)?;

fn day(town: &mut Town, schedule: &CompiledSchedule<Town>) -> Result<()> {
    schedule.run_phase("work", town)?;
    let newcomers = invited(&town.world.read::<Person>()?);
    let people = town.world.rows::<Person>() + newcomers;
    town.world.grow([Growth::to::<Person>(people)]);
    schedule.run_phase("evening", town)?;
    town.world.check()
}

match day(&mut town, &schedule) {
    Ok(()) => {
        town.world.moment.day += 1;
        town.world.save();
    }
    Err(_) => town.world.rewind(),
}
```

- `check` tells you whether a rule raised a fault.
- `save` remembers the world as it is now. It copies only what changed since the last save, so call it once a day. The first save has to come before the first day. `builder.open(seed)` makes it for you.
- `rewind` goes back to the last save, however far the day got: contents, numbers of rows, identities and the date. Tables added since then are gone.
- `grow` adds empty rows and leaves room for more. `append` adds rows you filled.
- `read_columns` brings the columns you name to the host in one go, either as they are now or as they were saved. `read_store` brings everything that shares a buffer.
- What your program itself remembers, such as a list of names, is yours to put back after a `rewind`.

**Adding tables later.** `world.keep(table)` adds a table that is saved and rewound with the rest. `world.adopt([table])` adds one that is not, such as a list you work out again every day. If only one play needs a table or a setting, use `world.beside([table])`. It gives you a second view of the same world with that table in it and costs next to nothing.

**Settings that last.** Give the world a setting or a shared buffer once with `world.tune(..)` or `world.supply::<T>(..)`, and every rule that asks for it finds it. A `Play` can still use its own with `play.tune(..)` or `play.supply::<T>(..)`.

A resource can also lie over a table, so that rules reach its words directly. `world.supply_over::<Table, T>(|table| ..)` looks the table up at each launch, so the resource is still right after the table grows, is replaced or is rewound. If rules write through the resource, name the columns in `const COLUMNS` of its `Resource` impl. Then those writes are saved and undone like any others.

**Tables that share a buffer.** Every table normally has its own piece of GPU memory, and a rule can only use about thirty pieces at once. If your rules look at many tables, put some of them together. Nothing else about them changes:

```rust
builder
    .stored_in::<Person>("town")
    .stored_in::<House>("town");
```

Tables in one store can have different numbers of rows. When one outgrows its room, the engine moves the whole store to a larger buffer. A world that is already running takes a store from `Store::laid`.

<a id="rows-of-other-tables"></a>**Rows of other tables.** A rule can hold a row in four ways:

| In a rule | What it shows |
| --- | --- |
| `mut person: PersonRow` | Your own row, with the changes you have made so far. |
| `people.at(id)` | Any row as it was before the step. You can only read it. |
| `people.live(id)` | Any row as it is at this moment. You can only read it, and the engine keeps no old values for it. |
| `people.claim(id)` | Another row to read and change like your own. |

`claim` takes a `Unique<Person>`, which promises that no two rows of the step name the same person. A column can hold one, and `Unique::assume(id)` makes one when you know it is true. In tests the engine checks the promise: when two threads write the same cell of claimed rows in one step, the day fails with `DoubleClaim`. The `testing` feature turns this on for other crates.

Use `live` only for cells that no other row changes in the same step. Otherwise the result depends on which thread comes first.

**Runs and overlays.** A run lets you pick one of several neighbouring columns of one type by number. An overlay adds columns to the rows of another table from some row on, so the first rows do not pay for them:

```rust
#[table]
pub struct Person {
    cash: u32,
    #[run(Hours, 3)]
    morning: u32,
    afternoon: u32,
    evening: u32,
}

#[table(within = Person)]
pub struct Trader {
    takings: u32,
}

#[table]
pub struct Job {
    worker: Unique<Person>,
    trader: Ref<Person>,
    part: u32,
}

#[system(over = Job)]
fn work(job: JobRow, people: Persons, traders: Traders) {
    let mut worker = people.claim(job.worker());
    worker.set_hours(At::<Hours>::new(job.part()), 4);
    worker.add_cash(traders.of(job.trader()).takings() / 10);
}

#[system(over = Trader)]
fn pocket(mut person: PersonRow, mut trader: TraderRow) {
    person.add_cash(trader.takings());
    trader.set_takings(0);
}
```

- `person.hours(at)`, `set_hours` and `add_hours` reach the run. The columns keep their own names too.
- `traders.of(id)` reads the overlay of a person, `live_of(id)` reads it at this moment, `beside(&person)` gives the overlay of a row you hold, and `claim_of(id)` claims it. A person without one reads as zeros, and writes to it are dropped.
- A rule over the overlay can take the person as well, as `pocket` does.
- The overlay lies in the same store as its table: `Store::laid(&device, "Person", [Plot::of::<Person>(&extents, people), Plot::of::<Trader>(&extents, traders).from_row(first)])`.

When the column itself depends on the row, `person.pick(person::cash::ID, 0).or(late, &person.pick(person::evening::ID, 0))` chooses a cell first and then reads or writes it once with `get` or `set`. The names of columns come from `bad_econ_core::table::ColumnMarker`.

**Names.** `#[table]` and `#[record]` make a module with the snake-case name, and a system's name is a value. So a system cannot be called `lamb` beside a `Lamb` record, and a variable cannot share a system's name. Rust reports these as mismatched types or duplicate definitions.

**What the engine does for you**

- It traces each system to learn which columns it reads and writes. Nothing has to be listed by hand. A system that decides something with `comptime!` from a setting is traced once for each value of that setting, so it only counts the columns it uses under that value. `#[access(..)]` still works where you want the compiler to enforce a list.
- It runs steps together in one GPU pass when they cannot affect each other.
- It keeps the old values of a column only if rows read their neighbours' values of a column the same step changes. When nothing else writes the column, the step saves them for the next one as it goes, without a separate copy.
- It sorts rows into a grid for `Near` and visits them in spatial order, so neighbours are close in memory. Row numbers never change.
- It keeps grids, totals and indexes until a column they depend on changes.
- `world.run(days)` sends up to 64 days to the GPU at once and checks them together. If one fails, it goes back and replays them to stop at the exact day. Worlds with births, deaths or host code run day by day, which costs about 2 ms a day at a million rows.

`Profile::of(&mut world, 10)` shows how long each of your systems takes. `world.schedule()` has `explain()`, which shows what runs together and why. `world.inventory()` lists the tables with their rows, bytes and columns.

**When something goes wrong.** A `Recording` runs some days under a `Lens` and keeps what happened. A failed day is undone and always fails the same way again, so you can run at full speed and look closely only afterwards:

```rust
if world.run(365).is_err() {
    let lens = Lens::default().faults();
    let recording = Recording::of(&mut world, lens, |world| world.run(1).map(drop))?;
    println!("{recording}");
}
```

```text
failed: day 4 raised Overdrawn
  day 4 / pay + visit: pay + visit raised Overdrawn, in pay, at Purse row 170 first, 10 times in all
      coins = 18446744073709551615
      spent = 1
```

| Lens | What it adds |
| --- | --- |
| `Lens::default()` | The stages, launches, reads and writes, in order and with their times. |
| `.faults()` | Which rule raised a fault, the first row that did, how many times, and the row's values after the launch. If the GPU stops answering, the launch that stopped it. Also any fault that was raised without the day being undone, which means nothing checked for it. |
| `.watching(..)` | Every change to a cell, or to a whole row with `Watch::row::<Account>(17)`, and who made it. |
| `.balances()` | Each launch that moves the balance of a `Conserved` quantity. The one that is never evened out is the leak. |
| `.contents()` | A fingerprint of every saved column a launch writes. `left.divergence(&right)` then finds the first stage where two recordings differ, and the launch that wrote the difference. It works across computers too, where the same stage can be split into other launches. |
| `.timed()` | The GPU time of each launch. |

`recording.timeline()` saved as JSON opens in [Perfetto](https://ui.perfetto.dev). A recording can itself be saved and loaded with `serde`.

Recording does not change what the rules compute, but it is slow: `faults`, `watching`, `balances` and `contents` wait for the GPU after the launches they look at. While nothing is recorded, the kernels are the same as without this feature, and a launch only checks a flag. The row that raised a fault needs one more GPU buffer. If a rule has none left, which can happen on Metal, the recording still names the launch but not the row.

## Crates

The workspace is split into layers. Each crate depends only on crates listed above it.

| Crate | What it holds |
| --- | --- |
| `bad_econ_words` | Number layouts and coded enums shared by the engine and the economy. |
| `bad_econ_domain` | Scenarios, state, goods, checkpoints and observations. Plain Rust with no GPU code. |
| `bad_econ_compute` | The GPU device, kernel launching, parallel building blocks and audited snapshots. |
| `bad_econ_core` | The simulation engine: tables, systems, schedules, pipelines, neighbour search and audited days. See [Write your own simulation](#write-your-own-simulation). |
| `bad_econ_analytics` | A separate input-output solver behind the `analyze` command. |
| `bad_econ_world` | The economy's `World`, which every subsystem shares: one engine world that holds all GPU state, with the scenario, clock and settings beside it. Also the economy's tables and the rail network. |
| `bad_econ_cartage` | Road transport: tariffs, cart crews and carter dispatch. |
| `bad_econ_freight` | Rail transport: routes, crews and capacity booking. |
| `bad_econ_routing` | Combines road and rail and picks the best route for each delivery. |
| `bad_econ_agents` | What households and firms do on their own: food, heating, production and property. Also the public sector: taxes, relief and medical officers. |
| `bad_econ_markets` | How they meet: assignment, orders, pricing, settlement, jobs, shopping and moving. |
| `bad_econ_economy` | The economy subsystem: the daily phases and market rounds. |
| `bad_econ_demography` | Births, aging and deaths. |
| `bad_econ_enterprise` | Firm formation, ownership, dividends, inheritance and acquisitions. |
| `bad_econ_finance` | Banks, loans and household support. |
| `bad_econ_research` | Research projects, equipment wear, natural stocks and single-household strikes. |
| `bad_econ_labor` | Unions, strikes, informers, strikebreakers and violence against union members. |
| `bad_econ_simulation` | The `Simulation` that owns the world, runs each day, undoes a day that fails and reports results. |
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

All three copy the test programs into their own folder first. On macOS, Metal lists the folder of the running program when it starts, and `target/debug/deps` can hold hundreds of thousands of files. Running a test with plain `cargo test` works too, but every start is slower.

Golden tests compare each day's state hash with the files in [`tests/golden/`](tests/golden/). After an intended change to the model, rewrite them with `BAD_ECON_BLESS=1`.

To measure speed:

```sh
cargo run --release -- benchmark --sizes 100000,1000000 --days 10
cargo gpu-10m --output target/gpu-10m.json
```

`benchmark` reports startup time and the median and slowest day. `gpu-10m` runs 10 million people for 60 days and checks the final state against a second run. `cargo run --release -- benchmark --help` lists the other options.
