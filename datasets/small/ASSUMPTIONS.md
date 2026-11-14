# Small dataset: sources and assumptions

Built by `adapters/generated.py` from `rp_supplynetpy_lp/data/generated/small` (the original generated example).

## Taken from the small dataset
| Item | Value |
|---|---|
| Suppliers | S1 Supplier A (Vietnam), S2 Supplier B (Taiwan), S3 Supplier C (Mexico) |
| Product A prices / capacities per week | S1 $11 / 60, S2 $10 / 80, S3 $13 / 50 |
| Lead times to warehouse W1 | S1 2, S2 3, S3 1 weeks |
| Horizon | 12 weekly periods |
| Product A demand | 100 units / week in total |
| Product A starting stock | 300 units in total |
| Product A holding cost / penalty | $0.2 per unit-week / $50 per lost unit |

## Added for the twin (generated or chosen)
| Item | Value | Why |
|---|---|---|
| Second product (B) | 60 units / week, holding $0.30, penalty $60 | exercise multi-product logic at the smallest size |
| Product B offers | S1 $15 / 30 per week, S3 $17 / 40 per week; S2 does not make B | partial offers |
| Shared supplier capacity | S1 80 / week, S3 70 / week (both below the sum of their product caps); S2 none | exercise the shared cap |
| Two warehouses | W1 North gets 60% of each product's demand, W2 South 40% | multi-warehouse network |
| Lead times to W2 | S1 3 weeks (one more than to W1), S2 3, S3 1 | generated |
| Transport cost per unit | S1 $0.50 / $0.80, S2 $0.40 / $0.60, S3 $0.30 / $0.20 (to W1 / W2) | generated |
| Demand variability | normal, sd = 10% of the mean, one shock per product per week shared by both warehouses | the original simple simulation used sd 10 for a mean of 100 |
| Product B starting stock | 3 weeks of demand (180), split 60/40 | same cover as product A |
| Planning safety factor | planner plans for mean + 1.0 x sd | buffer against random demand (decision to review) |
| Lookahead | 4 weeks | must exceed the longest lead time (3) |
| Runs, seed | 50, 42 | |

## Disruptions
Disruptions are not part of the dataset. Demonstration disruptions are scenario folders in `scenarios/small/` (edited copies of the model files; see `AGENT_GUIDE.md`).
