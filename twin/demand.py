"""Random demand shocks, identical across the scenarios of the same run (common random numbers).

HOW TO READ THIS FILE
  `shocks()` pre-draws one standard-normal shock z[p][t] per product and period for one simulation run.
  The simulation turns a shock into the period's demand with the world file:
      demand[w,p,t] = max(0, demand_mean(w,p,t) + demand_sd(w,p,t) * z[p][t])
  so a disruption that changes demand (world.py) changes the demand level, not the luck.

Each period, product p gets one shock shared by every warehouse, so a product's total demand has the
product's standard deviation.

Why pre-draw: the three scenarios (nominal, do nothing, recovery) of the same run get exactly the same
shocks. So when the scenarios differ, the difference comes from the disruption and the planning, not from
one scenario happening to draw busier days.
"""
from __future__ import annotations

import random

from .schema import Network


def shocks(net: Network, run_seed: int, extra_products: list[str] = ()) -> dict[str, list[float]]:
    """Return {product: [shock in period 0, period 1, ...]} for one run.

    Products of `net` (the base dataset) are drawn from one generator in sorted order, so their shocks never
    change. Products that exist only in a scenario's own data (extra_products) get their own generator, so
    adding one does not shift the others' draws.
    """
    rng = random.Random(f"demand-{run_seed}")
    H = net.params["horizon_periods"]
    products = sorted({p for (_, p) in net.demand_pairs()})   # sorted, so the draw order never changes
    z = {p: [rng.gauss(0.0, 1.0) for _ in range(H)] for p in products}
    for p in sorted(set(extra_products) - set(z)):
        r = random.Random(f"demand-{run_seed}-{p}")
        z[p] = [r.gauss(0.0, 1.0) for _ in range(H)]
    return z
