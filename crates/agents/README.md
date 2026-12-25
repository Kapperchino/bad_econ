# bad_econ_agents

What households, farms, mills, firms, landlords and the parish do by themselves: grow, grind, bake, heat, build, let homes, collect rent and pay relief. Buying, selling, wages and hiring belong to [markets](../markets/README.md).

Most of the crate is GPU functions that the phases in `crates/economy/src/phases/mod.rs` call for each account. The `schedule_*` functions add stages of their own, from `crates/economy/src/runtime.rs`.

## Modules

All paths are under `src/`.

| File | What it holds |
| --- | --- |
| `households/mod.rs` | The working day: how many minutes a person can still work. |
| `households/food.rs` | How much bread a household wants, and baking at home. |
| `households/heating.rs` | Burning coal and wood. |
| `households/home_production.rs` | The family farm, firewood and spare time. |
| `production/farming.rs` | Commercial farms: sowing, harvest, selling through the year. |
| `production/milling.rs`, `production/grist.rs` | Mills, and grinding farmers' own grain for a toll. |
| `production/handicrafts.rs` | Wood and tools made on farms. |
| `production/enterprises.rs` | Growth, methods, equipment, reserves, dormancy. |
| `property/mod.rs` | Land and construction work. |
| `property/enclosure.rs` | Growing farms taking over household land. |
| `property/landlords.rs`, `property/lettings.rs` | Rental buildings, and letting homes each morning. |
| `property/rent.rs`, `property/premises.rs` | Rent of homes and firms, and yearly repairs. |
| `public/treasury.rs`, `public/census.rs`, `public/earner.rs` | Taxes, benefits, and who counts as poor or unemployed. |
| `public/medicine.rs` | Medical officers. |

## The working day

A person works at most 14 hours a day, paid and unpaid together. What is left after paid work goes to the family farm, then baking, then firewood. Farming and firewood need land and a tool.

## Farming

- A hired worker grows 20 kg of wheat in a shift. A farm household's worker grows 10 kg on its own land.
- Work through the growing season builds up the crop, and wheat is brought in during the harvest, from 28 September to 27 October. One harvest shift reaps what eight growing shifts raised. Wheat still standing on the last day is lost.
- Flax, cotton and dye come in at once when the harvest opens.
- Farms aim for a quarter more than demand, spread their stock over the days to the next harvest, and keep cash back to pay for it. Farms of 100 hectares or more sell straight to mills.
- Each kilogram of wheat brings a kilogram of fodder, priced at two-thirds of the wheat. On the first day of the harvest farms use up last year's unsold fodder.
- A household grows grain to sell only when a unit fetches at least 8/7 of the wages the work would earn, or when it has no other work. Otherwise it grows what it needs to eat. It keeps back seed.
- In industrial scenarios with household farming and no `property` section, a wheat farm that adds capacity takes over the nearest household plots within `search_radius`, with the crop and grain on them.

## Milling

| Mill | Crew | Flour a week |
| --- | --- | --- |
| Traditional windmill | 1 | 2,000 kg |
| Tower windmill | 4 | 10,000 kg |
| Watermill | 9 | 24,000 kg |
| Steam mill | 6 | 32,000 kg |

- Five grain make four flour. A steam mill also burns as much coal as it grinds grain.
- Steam needs a crew of at least four, access to the method and its machines. A mill uses it on days it makes at least as much as without.
- Farm households take their own grain to a mill and pay a toll of 125% of its wage cost. If the mill's flour runs short, they share it in proportion.

## Food and heating

- With `PurchasingPower` food, as in generated industrial scenarios, a household wants bread worth four-fifths of its expected daily income and savings, but at least one portion a head and at most two. With `Nominal` food the portions follow from its pay: 1, 2 or 10.
- A household with land bakes 64 bread from 25 flour.
- Homes are heated below 10 °C. A unit of coal gives two units of heat, a unit of wood one. Below 0 °C the need beyond two units a head counts as frost, and households keep fuel back for it.

## Handicrafts

An owner of a wheat farm on woodland gives spare time once a week to two crafts of up to five hours each: felling wood, and making tools from it. The farm keeps 5 wood and 2 tools, sells the rest, and makes no more while it holds a full lot beyond that. It raises its price when it sells out, and lowers it at a weekly review when nothing has sold.

## Firms

- A firm adds units when demand or storage outgrows them, as far as its spare cash allows and only if its owner is one who expands. By default 298 in 1,000 owners of small businesses are, and 460 in 1,000 of industrial ones.
- A new building needs its builder-days, a least number of days and its machines. Builder-days not used on the day are lost. The founder of a building firm raises its workshop by hand, and an owner in a town with no known seller of tools brings the family's own.
- A firm uses its better method only when it has the machines and inputs and would make at least as much. Otherwise it falls back to the basic recipe.
- Equipment worn below 70% is repaired with a tool. Firms fit safety guards when they can spare a tool and 5,000 cash. `labor_protection` makes them do it when they hold a tool.
- A firm that cannot fund its next payroll and rent goes `Dormant`. A day counts as idle when it also sells nothing and has no crop, or when rent is overdue. After 30 idle days in a row it is `Liquidating`. [Enterprise](../enterprise/README.md) closes it.

## Homes and rent

- Homes are let each morning, cheapest first, within an hour's commute of the job. Tenants who paid their rent keep theirs.
- Landlords raise the rent when they turn people away and lower it when homes stand empty. Those who expand build when they are full.
- Farm households with land pay no rent.
- A household that cannot pay in full loses its home. It is housed again when it can pay what it owes.
- A group keeps homes for as many of its members as its cash pays for. `housing_available` says how many that is. The others owe what is unpaid and [leave the group](../enterprise/README.md) with that debt. A group of one follows the same rule: it can pay or it cannot.
- Firms pay rent for every unit. Rent 30 days overdue puts a firm into liquidation. Yearly repairs take 1.5% of the work a building took.

## Public funds

These run when a [statute](../domain/README.md#statutes) on revenue or welfare is in force, after wages are paid.

1. Income tax is taken from the day's wages. [Enterprise](../enterprise/README.md) collects corporate tax.
2. Medical officers are paid first.
3. Claims are added up: poor relief, the income floor after tax, pensions and unemployment benefit.
4. The poor rate covers what the funds cannot. Firms share it by their cash above running costs, up to the legal rate.
5. If that is not enough, every claim is cut by the same share.

- Poor relief goes to landless households that are not on strike. It counts the bread, fuel and cash they have, at the prices of their own shop.
- Strikers, landholders and owners of firms are not unemployed.
- The money stays in the accounts of those who paid until it is spent. What was raised must equal what was paid out plus what is left.
- Medical officers are appointed each morning. Full care takes 10 minutes a head each day, from a practice day of 10 hours or the legal limit. They are hired from people without work or paid no more than the post, earn the average wage, and pay income tax. Care follows the minutes the funds can pay for, so without revenue there is none.
