# Medium dataset: sources and assumptions

Built by `adapters/supplygraph.py` from SupplyGraph (Wasi, Islam & Akib, 2024, arXiv 2401.15299;
LGPL-2.1), an FMCG company in Bangladesh, 1 Jan - 9 Aug 2023. Generated values use seed 2026.

## Size
40 products (27 with demand on the base day) · 25 suppliers (plants) ·
13 warehouses (storage locations) · 264 supplier-product offers · 325 lanes ·
2755 supplier-product-warehouse routes · 56 daily periods.

## Taken from the data
| Item | Rule |
|---|---|
| Suppliers | the 25 plants (`PL<code>`), region = plant network (19xx or 21xx) |
| Products | the 40 products; the duplicated `POP001L12P` sales and production columns are added together |
| Offers | product-plant pairs from `Nodes Type (Plant & Storage).csv` |
| Warehouses | the 13 storage locations (`SL<code>`) |
| Recorded lanes | each plant's own storage location(s); plant 1920 feeds two (1130 and 2030) |
| Demand mean | sales orders on **2023-03-30** (Thursday) per product: 33,094 units in total, close to the 221-day average of 35,082 |
| Demand sd | each product's standard deviation of daily sales over all 221 days (Fridays and holidays included) |

## Derived by rule
| Item | Rule |
|---|---|
| Demand split | a warehouse's share of a product's demand = number of that product's plants feeding the warehouse / total (plant 1920 counts for both of its storage locations) |
| Capacity per supplier-product | product's average daily production over 221 days / number of plants making it |
| Supplier total capacity | sum of its supplier-product capacities (so it never binds on its own; it scales with supplier-wide disruptions) |
| Total capacity vs demand | capacity 34,663 units/day vs base-day demand 33,094 units/day (1.05x) |
| Initial inventory | 7 days of mean demand per warehouse and product |

## Generated (seed 2026)
| Item | Rule |
|---|---|
| Base price per product | uniform $1.00-$5.00 per unit |
| Supplier-product price | base price x uniform 0.95-1.10 |
| Holding cost | 25% of the base price per year, per day = price x 0.25 / 365 |
| Lost-sale penalty | 3 x base price |
| Lead time, recorded lane | 1-2 days (one value per plant) |
| Lead time, other lanes | recorded lead time + 1-3 days; longest lane 5 days |
| Transport cost | $0.03 per unit on the recorded lane; other lanes $0.03 + $0.03 per extra day + up to $0.02 |
| Planning safety factor | planner plans for mean + 1.0 x sd (decision to review) |
| Horizon, lookahead | 56 days, 14 days (lookahead must exceed the longest lead time) |
| Runs, seed | 10 runs (the medium model is larger), seed 42 |

## Consequences to keep in mind
- **Products with no sales on the base day get no demand:** ATPA1K24P, ATPPCH5X5K, EEA200G24P, EEA500G12P, MAC1K25P, MAHS025K, MAP1K25P, MAPA1K24P, POP015K, SO0500M24P (10 products).
- **Some products are short of capacity even without a disruption**, because base-day demand exceeds their average production (largest gaps):

| Product | Base-day demand | Capacity (all plants) | Demand / capacity |
|---|---|---|---|
| SOS001L12P | 9,653 | 7,481 | 1.3x |
| POP001L12P | 1,591 | 1,260 | 1.3x |
| MASR025K | 370 | 87 | 4.3x |
| POP002L09P | 349 | 163 | 2.1x |
| POP500M24P | 475 | 296 | 1.6x |
| POPF01L12P | 353 | 178 | 2.0x |
| POV002L09P | 716 | 566 | 1.3x |
| SOS500M24P | 2,872 | 2,809 | 1.0x |

- **Products sold on the base day but never produced in the data are left out of demand** (capacity would be zero under the rule, so every unit would be lost): SO0001L12P, SO0002L09P, SO0005L04P. Their base-day sales: 15 units.
- Historical sd is large relative to some base-day means, and draws are cut off at zero, so realized average demand is somewhat above the base-day mean for those products.
- In a period with a capacity loss, the supplier produces at the reduced rate and can ship at most its reduced capacity that period (stock above it is removed at the period start), which is what the planner assumes.

## Disruptions
Disruptions are not part of the dataset. Demonstration disruptions are scenario folders in `scenarios/medium-supplygraph/` (edited copies of the model files; see `AGENT_GUIDE.md`).
