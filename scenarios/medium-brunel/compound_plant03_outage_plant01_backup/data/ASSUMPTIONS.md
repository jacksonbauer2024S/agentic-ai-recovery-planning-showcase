# Medium-Brunel dataset: sources and assumptions

Built by `adapters/brunel.py` from the Brunel University supply chain logistics dataset (Dzalbs & Kalganova;
`brunel-data.xlsx`). The data is one day of orders (26 May 2013, 9,215 orders) routed from 19 plants to
one destination port, PORT09, plus the network's current constraints. Nothing in this dataset is random.

## How Brunel maps to the twin
| Twin element | Brunel source | Rule |
|---|---|---|
| Unit | - | **1 unit = 1 order** (plant capacity is counted in orders per day) |
| Suppliers | WhCapacities, WhCosts | the 19 plants; daily order capacity = total capacity shared by all families |
| Products | ProductsPerPlant, VmiCustomers | **20 families**: orders grouped by their set of allowed plants; a VMI plant may only serve its listed customers |
| Demand points | OrderList customers | the 9 largest customers + "all other customers" (COTH), all at PORT09 |
| Offers | ProductsPerPlant | every allowed plant of a family |
| Lanes | PlantPorts, FreightRates | every plant -> every demand point (same port, so lanes differ by plant only) |

## Demand
- Mean = the snapshot's orders per (demand point, family) x **0.1254**. The scale makes the PLANT03-only family
  (6,868 orders) use 85% of PLANT03's 1,013 orders/day. Brunel's day has
  9,215 orders against 5,791 orders/day of total capacity, so it cannot be used unscaled.
- Total mean demand: **1,155.3 orders/day**.
- sd = sqrt(mean) (Poisson-like). Small cells (mean below 1) are cut off at zero in the simulation, so their realized
  mean is slightly higher.

| Family | Allowed plants | Snapshot orders | Mean orders/day | Avg units/order |
|---|---|---|---|---|
| F01 | PLANT03 | 6,868 | 861.0 | 3,897 |
| F02 | PLANT02 or PLANT03 | 861 | 107.9 | 454 |
| F03 | PLANT03 or PLANT04 | 387 | 48.5 | 1,260 |
| F04 | PLANT12 | 274 | 34.4 | 358 |
| F05 | PLANT02 or PLANT03 or PLANT10 | 182 | 22.8 | 382 |
| F06 | PLANT03 or PLANT05 | 180 | 22.6 | 1,379 |
| F07 | PLANT16 | 173 | 21.7 | 1,417 |
| F08 | PLANT03 or PLANT09 | 74 | 9.3 | 11,765 |
| F09 | PLANT13 | 71 | 8.9 | 548 |
| F10 | PLANT03 or PLANT07 or PLANT08 | 47 | 5.9 | 3,678 |
| F11 | PLANT07 or PLANT08 | 36 | 4.5 | 1,496 |
| F12 | PLANT05 or PLANT07 or PLANT08 | 19 | 2.4 | 2,633 |
| F13 | PLANT12 or PLANT18 | 14 | 1.8 | 504 |
| F14 | PLANT12 or PLANT13 | 14 | 1.8 | 526 |
| F15 | PLANT01 or PLANT13 | 10 | 1.3 | 287 |
| F16 | PLANT03 or PLANT10 | 1 | 0.1 | 408 |
| F17 | PLANT13 or PLANT16 | 1 | 0.1 | 276 |
| F18 | PLANT13 or PLANT18 | 1 | 0.1 | 289 |
| F19 | PLANT13 or PLANT14 | 1 | 0.1 | 476 |
| F20 | PLANT08 | 1 | 0.1 | 1,086 |

| Demand point | Customer | Snapshot orders |
|---|---|---|
| C01 | V55555555555555_8 | 976 |
| C02 | V555555_6 | 762 |
| C03 | V55555_2 | 758 |
| C04 | V5555555_22 | 693 |
| C05 | V5555_33 | 691 |
| C06 | V55555555_7 | 618 |
| C07 | V55555555_5 | 531 |
| C08 | V555555555_27 | 521 |
| C09 | V555555555555555_29 | 385 |
| COTH | all other customers | 3,280 |

## Costs and lead times
| Item | Rule |
|---|---|
| Price per order (supplier-family) | plant's warehouse cost per unit x the family's average units per order |
| Freight per order, lead time | cheapest carrier option from the plant's port to PORT09: cost = max(minimum cost, rate x weight) in the order's weight bracket, averaged over all 9,215 order weights; lead time = that option's transit days (at least 1) |
| PLANT16 | sits at PORT09 (its historical orders were customer pickups, CRF): freight $0, lead time 1 day |
| Holding cost | 25% of the order value per year (order value = mean price over the family's plants), per day |
| Lost-order penalty | 3 x order value |
| Starting stock | 7 days of mean demand per demand point and family |
| Horizon, lookahead | 56 days, 21 days (must exceed the longest lead time, 14 days) |
| Planning safety factor, runs, seed | 1.0, 10 runs, seed 42 |

| Plant | Capacity (orders/day) | Warehouse cost / unit | Port | Cheapest option | Lead (days) | Freight / order |
|---|---|---|---|---|---|---|
| PLANT01 | 1,070 | $0.567 | PORT02 | V444_5 DTP AIR | 2 | $5.78 |
| PLANT02 | 138 | $0.478 | PORT03 | V444_8 DTD AIR | 14 | $19.89 |
| PLANT03 | 1,013 | $0.518 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |
| PLANT04 | 554 | $0.429 | PORT05 | V444_5 DTP AIR | 3 | $6.54 |
| PLANT05 | 385 | $0.488 | PORT06 | V444_5 DTP AIR | 2 | $5.99 |
| PLANT06 | 49 | $0.554 | PORT06 | V444_5 DTP AIR | 2 | $5.99 |
| PLANT07 | 265 | $0.371 | PORT02 | V444_5 DTP AIR | 2 | $5.78 |
| PLANT08 | 14 | $0.523 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |
| PLANT09 | 11 | $0.465 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |
| PLANT10 | 118 | $0.494 | PORT02 | V444_5 DTP AIR | 2 | $5.78 |
| PLANT11 | 332 | $0.555 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |
| PLANT12 | 209 | $0.773 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |
| PLANT13 | 490 | $0.470 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |
| PLANT14 | 549 | $0.634 | PORT07 | V444_2 DTP AIR | 5 | $10.84 |
| PLANT15 | 11 | $1.415 | PORT08 | V444_2 DTD AIR | 6 | $21.42 |
| PLANT16 | 457 | $1.920 | PORT09 | - CRF none | 1 | $0.00 |
| PLANT17 | 8 | $0.429 | PORT10 | V444_2 DTP AIR | 3 | $16.18 |
| PLANT18 | 111 | $2.036 | PORT11 | V444_2 DTP AIR | 5 | $8.28 |
| PLANT19 | 7 | $0.640 | PORT04 | V444_0 DTP AIR | 3 | $1.96 |

## Consequences to keep in mind
- **Little supplier choice:** most orders can only go to PLANT03, so most recovery has to come from timing and
  stock, not from switching plants. The flexible families (PLANT03 with PLANT02, 04, 05, 09, 10, ...) are where
  re-planning can move volume.
- **Units are orders:** an order of 235 units and one of 562,000 units count the same toward capacity, as in Brunel.
- **Freight per lane is averaged over all order weights,** not the weights of the families that use the lane.
- Carrier V44_3 (discontinued, CRF only) does not appear in the rate tables and is not used.

## Disruptions
Disruptions are not part of the dataset. Demonstration disruptions are scenario folders in `scenarios/medium-brunel/` (edited copies of the model files; see `AGENT_GUIDE.md`).
