# bad_econ_domain

Scenarios, goods, recipes, laws and saved state, as plain Rust types. Nothing here runs on the GPU. The other crates turn these types into tables and kernels.

## Modules

All paths are under `src/`.

| Files | What they hold |
| --- | --- |
| `scenario.rs`, `scenario/` | `ScenarioConfig` (the JSON file), `Scenario` (a checked one), generated scenarios, the opening `State`, old file versions. |
| `goods.rs`, `measures.rs`, `storage.rs` | `Good`, its inputs, prices and uses, and what a unit weighs and how much room it takes. |
| `recipes.rs`, `industry.rs`, `food.rs`, `handicrafts.rs` | What a crew makes in a shift, better production methods, farm yields, mills. |
| `shifts.rs`, `calendar.rs` | Shift lengths, opening hours, seasons and weather. |
| `legislation.rs` | `Statute` and `Legislation`. |
| `groups.rs`, `cohorts.rs`, `firms.rs` | How people and firms are put into groups when a world is made. |
| `employment.rs`, `occupations.rs`, `population.rs`, `resources.rs`, `supply.rs` | Who opens with which job, land and home, and where natural goods are found. |
| `enterprise.rs`, `company.rs`, `property.rs`, `landlords.rs`, `rent.rs`, `railway.rs` | Settings and records of firms, companies, buildings, landlords and railways. |
| `labor.rs`, `bargaining.rs`, `payroll.rs`, `finance.rs`, `research.rs`, `demography.rs` | Settings for the optional parts of a scenario. |
| `state.rs`, `phase.rs`, `checkpoint.rs`, `audit.rs` | `State` and its `Field`s, the `Phase`s of a day, `Checkpoint`, and `StateAudit`, which rejects an impossible state. |
| `observation.rs`, `inspection.rs`, `diagnostics.rs`, `network.rs` | Reports read from a state. |
| `arithmetic.rs` | Checked whole-number arithmetic and random draws keyed by seed. |

## Scenarios

`Scenario::new` checks a `ScenarioConfig` and is the only way to get a `Scenario`. `Scenario::for_people` generates one, and `Scenario::initial` builds the state of its first day. The files in [`scenarios/`](../../scenarios) are examples.

- A file gives `people` or `households`, not both. `groups` needs `people`, and defaults to one group for every ten.
- Unknown fields are errors. Settings are checked while the file is read.
- `version` is 11. Versions 1 to 10 are read and converted.
- `economy` is `Agrarian` or `Industrial`. Generated agrarian firms make only grain, flour and bread.
- `experiment` is `Baseline`, `Shortage` (`buffer_days` is 0), `Transport` (slow shipments) or `Concentrated` (everybody in the middle of the map).
- Farms, mines and forests need their natural good underfoot, or they produce nothing. A generated map has four patches of each. `resources` can place them by hand.
- Generated scenarios have a firm for every hundred people, and at least 66 when industrial. A generated agrarian economy, which cannot group its firms, has at most 20,000.
- `firm_groups` puts several firms in one row. It needs `people` and an industrial economy, and cannot be used with `population`, `property` or `finance`. There can be as many rows as firms, so a row can be a single firm, and there may be 20,000 firms for each row asked for.
- Generated industrial populations open with the occupations of the 1851 census. One household in thirty farms, unless `landless_share` says otherwise. The others open with an employer as far as there are jobs.

Other crates describe the rules behind the optional sections: [labor](../labor/README.md) for `labor`, [finance](../finance/README.md) for `finance`, [research](../research/README.md) for `research`, [world](../world/README.md) for `railway`, and [agents](../agents/README.md) for `property`, `rent` and `household_production`.

## Goods and recipes

There are 23 goods. Everything but fodder has producers of its own. Fodder comes with the wheat harvest, one for each grain.

A firm is built from production units, each with a fixed crew. With `"shifts": "Historical"`, which generated industrial scenarios use, a full crew makes this in one shift:

| Good | Made from | Crew | Output |
| --- | --- | --- | --- |
| Grain, flax, cotton, dye | Land | 5 | By season |
| Iron | Mines | 30 | 39 |
| Coal | Mines | 100 | 9,700 |
| Wood | Forest | 4 | 2,550 |
| Flour | Grain | 1 to 9 | By mill |
| Bread | Flour | 3 | 1,280 from 500 flour |
| Steel | Iron 20%, coal 35% | 8 | 8 |
| Tools | Iron 50%, wood 5% | 3 | 23 |
| Glass | Coal 15% | 30 | 950 |
| Linen | Flax 35% | 10 | 160 |
| Cloth | Cotton 30%, dye 3% | 10 | 7 |
| Clothes | Cloth 40%, linen 10% | 6 | 5 |
| Luxury clothes | Clothes 45%, dye 3% | 6 | 5 |
| Furniture | Wood 40%, tools 3% | 6 | 60 |
| Luxury furniture | Furniture 45%, glass 5% | 6 | 60 |
| Locomotives | Steel 45%, tools 5% | 100 | 1 |
| Construction | Wood 17%, tools 3% | 10 | 1 for each builder |
| Housing | Construction | | Let by landlords |
| Railway | Coal, steel and locomotives | | Track and rail service |

- Percentages are the input's share of the output's value at opening prices. `BuildingRecipe` turns them into amounts.
- With `"shifts": "Packets"`, the default for files, recipes come from `packet_minutes` and `packet_output` instead.
- A `ProductionMethod` such as power looms takes two-thirds of the labor and doubles the output. It needs its `Technology` and a larger building with more machines.
- `Bulk::of` gives a unit's weight and volume. A unit of coal is 16 kg, a unit of cloth 2.5 kg and a unit of raw cotton 10 g.
- To add a good, add a variant to `Good` and fill in every `match` the compiler reports.

## Shifts and opening hours

These are the hours around 1850. A firm runs the number of shifts that comes closest to filling its opening hours. Under a shorter legal working day it shortens the shifts and fits in more of them where the hours allow.

| Trade | Shift | Open | Evidence |
| --- | --- | --- | --- |
| Iron and steel | 12 h | 24 h | [Children's Employment Commission, 1864–65](https://www.marxists.org/archive/marx/works/1867-c1/ch10.htm) |
| Glass | 10 h | 24 h | Same |
| Flour mills | 12 h | 24 h | None found |
| Railways | 12 h | 24 h | [Commons, 1862](https://api.parliament.uk/historic-hansard/commons/1862/jul/22/committee-moved-for); night running is assumed |
| Bakeries | 14 h | 18 h | [Chambers's Journal, 1848](https://www.victorianlondon.org/professions/bakers.htm) |
| Clothes | 14 h | 16 h | [Needlewomen, 1863](https://www.marxists.org/archive/marx/works/1867-c1/ch10.htm) |
| Shops | 14 h | 15 h | Same |
| Coal mines | 12 h | 12 h | [Lords, 1842](https://api.parliament.uk/historic-hansard/lords/1842/jun/24/mines-and-collieries) |
| Warehouses | 12 h | 12 h | None found |
| Linen, cloth, farms | 10½ h | 10½ h | [Factory Acts](https://www.marxists.org/archive/marx/works/1867-c1/ch10.htm), for the mills |
| Tools and locomotives | 10 h | 10½ h | Same |
| Building | 10 h | 10 h | [Builders' strike, 1859](https://en.wikipedia.org/wiki/London_builders%27_strike_(1859)) |
| Wood, furniture, medical officers | 10 h | 10 h | None found |

Nobody works more than 14 hours a day under any law.

## Statutes

A customary setting leaves the economy as it runs without the statute. A file lists only the statutes it changes, as in `"legislation": { "income_tax": 120, "pensions": 400 }`. Generated industrial scenarios open with the poor law of 1834: `poor_relief` 7 and `poor_rate` 1000.

| Statute | Range | Customary | Effect |
| --- | --- | --- | --- |
| `minimum_wage` | 0–40 per minute | 0 | Lowest wage a firm may offer. |
| `workday_limit` | 360–840 minutes | 840 | Longest day an employer may ask of one person. |
| `child_labor` | 8–18 years | 15 | Youngest age for paid work. |
| `labor_protection` | 0–900‰ | 0 | Safety standard at work. It also makes the police pursue owners who have union members killed. |
| `union_protection` | 0–1000‰ | 0 | Daily chance that the law backs a firm's union on pay, and each member against dismissal. |
| `income_tax` | 0–500‰ | 0 | Share of wages. |
| `corporate_tax` | 0–500‰ | 0 | Share of a firm's daily profit. |
| `poor_rate` | 0–1000‰ | 0 | Most of its spare cash a firm can be charged in a day for claims the public funds cannot pay. |
| `poor_relief` | 0–28 days | 0 | Days of bread, and fuel in frost, guaranteed to landless households. |
| `income_floor` | 0–2000 a head | 0 | Daily income every household is topped up to. |
| `pensions` | 0–2000 a head | 0 | Daily pension past retirement age, 65 by default. |
| `unemployment_benefit` | 0–6000 a head | 0 | Daily benefit for each worker without a job. |
| `healthcare` | 0–1000‰ | 0 | Share of people under medical officers. Full care halves deaths from illness. |

[Agents](../agents/README.md) describes how the public funds are raised and spent.

To add a statute, add a variant to `Statute` with its scale, chapter, title and summary. Scenario files, checkpoints, `--law` and the viewer's Parliament pick it up. Kernels read it with `config.statutes.setting(Statute::MinimumWage)`, so a change of law needs no recompiling.

## Group attributes

People are grouped by `Kinship` in `groups.rs`, a list of [attributes](../words/README.md):

| | Attributes |
| --- | --- |
| Strict | `Status`, `Region`, `District`, `Employer`, `Union` |
| Loose | `Landlord`, `Wealth` |
| Fine | `Town`, `FineWealth`, `Home`, `Age`, `Sex` |

- People who differ in a strict one are never in the same group, even if that makes more groups than asked for.
- When a world is made, groups are divided by as many attributes as the number of groups allows. Then the largest groups are divided by one more.
- People the scenario names, such as owners and borrowers, get a group of their own.
- To add an attribute, add a line where it belongs. The compiler asks for its opening value in `cohorts.rs` and for its value during play in `crates/enterprise/src/regrouping.rs`.
- `groups`, `firm_groups` and `order_groups` in a scenario are a number or `"each"`, for no groups. They do not depend on each other.
- When some members leave a group, `SHARED_FIELDS` are split in proportion, `AVERAGED_FIELDS` are averaged with the group they join, and `COMMON_FIELDS` are copied into a new group. `UnionMembers` counts some of the workers, and those who leave take their share of them. [Enterprise](../enterprise/README.md) does the moving.

## Groups of firms

When a world is made, `firms.rs` first works out every firm as if none were grouped: its trade, whether it is a producer, a store or a distributor, and where it stands. A world with more than 200,000 firms uses 200,000 model firms that each stand for several, or two for each row if that is more. Then it groups them by `Calling`:

| | Attributes |
| --- | --- |
| Strict | `Trade`, `Model` |
| Fine | `District`, `Station`, `Town`, `Site` |

- A row takes its site, identity and owner from its first firm.
- A row holds at most four times the average number of firms, so there can be somewhat more rows than asked for.
- The railway is laid between the firms themselves, not between rows, so a world has the same routes however its firms are grouped.
- Scenarios of version 10 and older are grouped by number, as they were when they were saved.
- The firms in a row share a trade, a site and an owner. `Establishments` counts those that are open and those that have closed.
- `capacity` is the total for the row. `typical_capacity` is that of one firm.
- Rules about a single firm, such as its opening stock or whether it is large enough to sell direct, look at a typical firm. Amounts are then multiplied by the number of open firms.
- Reports count firms. `firm_groups` in an observation is the number of rows.
