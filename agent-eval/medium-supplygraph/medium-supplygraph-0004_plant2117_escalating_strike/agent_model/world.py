"""The REAL world the simulation plays out: what is actually true, period by period.

THIS FILE IS EDITED BY THE MODELER AGENT (one edited copy per disruption scenario, see AGENT_GUIDE.md).
The base copy in twin/ is the nominal world. A scenario folder holds an edited copy that describes the world
with the disruption; the "do nothing" and "recovery" scenarios run in it from period 0.

optimization_engine.py says what the planner BELIEVES; this file says what IS. They are separate on purpose:
the simulation is the independent check of the plan, and a planner that believes the wrong thing shows up as
refused orders, late arrivals and lost sales. The check (python -m twin.cli check) lists every parameter in
which the two files disagree, so a mismatch is always visible to the skeptic.

HOW TO READ THIS FILE
  Section 1  PARAMETERS      one small function per real-world input, per period t (0 = first period).
  Section 2  SUPPLIER RULE   confirm_orders(): how suppliers accept the planner's orders each period.
  Section 3  EVENTS          extra_processes(): SimPy processes for one-off events (stock destroyed, ...).
The simulation mechanics (SupplyNetPy network, clock, bookkeeping) are in simulation.py and read only this file.

What the simulation applies, and when:
  offer/supplier capacity   at the start of each period (production rate; stock above the period's
                            capacity is removed) and in confirm_orders (orders above it are refused)
  lead_time                 when an order ships (period of shipping)
  demand_mean / demand_sd   the period's customer order: max(0, mean + sd x shock); the shock is shared
                            by all scenarios of a run (common random numbers)
  unit_price, transport     the cost of each unit that arrives, at the price of the period it was ordered
  holding, penalty          for the whole horizon (one value per product)
  initial_inventory         stock at day 0
  warehouse capacity        not enforced by the simulation (the LP plans within it); to model a warehouse
                            losing space, remove stock in extra_processes
"""
from __future__ import annotations

from collections import defaultdict

from twin.schema import Network


# =====================================================================================================
# SECTION 1. PARAMETERS (the truth). Base: read from the dataset, the same in every period.
#   Return None for a capacity to mean "no limit".
# =====================================================================================================

def unit_price(net: Network, s: str, p: str, t: int) -> float:
    """Price per unit actually paid for product p from supplier s, for an order placed in period t."""
    return net.offers[(s, p)]["price"]


def transport_cost(net: Network, s: str, w: str, t: int) -> float:
    """Transport cost per unit actually paid on lane s -> w, for an order placed in period t."""
    return net.lanes[(s, w)]["transport"]


def lead_time(net: Network, s: str, w: str, t: int) -> int:
    """Actual lead time in periods (whole number >= 1) of a shipment leaving on lane s -> w in period t."""
    return net.lanes[(s, w)]["lead"]


def demand_mean(net: Network, w: str, p: str, t: int) -> float:
    """Mean customer demand at warehouse w for product p in period t."""
    return net.demand[(w, p)]["mean"]


def demand_sd(net: Network, w: str, p: str, t: int) -> float:
    """Standard deviation of customer demand at warehouse w for product p in period t."""
    return net.demand[(w, p)]["sd"]


def holding_cost(net: Network, p: str) -> float:
    """Cost of holding one unit of product p for one period."""
    return net.products[p]["holding"]


def lost_sale_penalty(net: Network, p: str) -> float:
    """Penalty per unit of product p demand that is not served."""
    return net.products[p]["penalty"]


def offer_capacity(net: Network, s: str, p: str, t: int) -> float | None:
    """Units of product p supplier s can really supply in period t (None = no product-specific limit)."""
    cap = net.offers[(s, p)]["capacity"]
    # DISRUPTION EDIT: strike at Plant 2117 escalates - output falls 25% in periods 10-16, 50% in 17-23, 75% in 24-30
    if s == "PL2117" and cap is not None:
        if 10 <= t <= 16:
            return cap * (1 - 25 / 100)
        if 17 <= t <= 23:
            return cap * (1 - 50 / 100)
        if 24 <= t <= 30:
            return cap * (1 - 75 / 100)
    return cap


def supplier_capacity(net: Network, s: str, t: int) -> float | None:
    """Units supplier s can really supply in period t over all its products (None = no shared limit)."""
    cap = net.suppliers[s]["total_capacity"]
    # DISRUPTION EDIT: strike at Plant 2117 escalates - output falls 25% in periods 10-16, 50% in 17-23, 75% in 24-30
    if s == "PL2117" and cap is not None:
        if 10 <= t <= 16:
            return cap * (1 - 25 / 100)
        if 17 <= t <= 23:
            return cap * (1 - 50 / 100)
        if 24 <= t <= 30:
            return cap * (1 - 75 / 100)
    return cap


def route_open(net: Network, s: str, p: str, w: str, t: int) -> bool:
    """Whether supplier s really accepts orders of product p for warehouse w in period t."""
    return True


def initial_inventory(net: Network, w: str, p: str) -> float:
    """Units of product p in stock at warehouse w at day 0."""
    return net.initial_inventory.get((w, p), 0.0)


# =====================================================================================================
# SECTION 2. SUPPLIER RULE. How suppliers confirm the planner's orders each period.
#   Base: orders on closed routes are refused; then orders above a real capacity are scaled down
#   proportionally (first per product, then per supplier). The refused units never arrive.
# =====================================================================================================

def confirm_orders(net: Network, t: int, orders: dict) -> tuple[dict, float]:
    """orders {(s,p,w): units} -> (confirmed orders, units refused)."""
    routes = set(net.routes())
    ok = {k: q for k, q in orders.items() if k in routes and route_open(net, *k, t)}
    # 1. supplier-product limits
    by_offer = defaultdict(list)
    for (s, p, w) in ok:
        by_offer[(s, p)].append((s, p, w))
    for (s, p), keys in by_offer.items():
        cap = offer_capacity(net, s, p, t)
        tot = sum(ok[k] for k in keys)
        if cap is not None and tot > cap + 1e-9:
            for k in keys:
                ok[k] *= cap / tot
    # 2. shared supplier limits (after step 1)
    by_supp = defaultdict(list)
    for (s, p, w) in ok:
        by_supp[s].append((s, p, w))
    for s, keys in by_supp.items():
        cap = supplier_capacity(net, s, t)
        tot = sum(ok[k] for k in keys)
        if cap is not None and tot > cap + 1e-9:
            for k in keys:
                ok[k] *= cap / tot
    refused = sum(orders.values()) - sum(ok.values())
    return {k: q for k, q in ok.items() if q > 1e-9}, refused


# =====================================================================================================
# SECTION 3. EVENTS. One-off things that happen during the run. Base: none.
#   ctx gives: env (SimPy clock, in days), L (days per period), H (periods), net,
#              nodes {"s:p" supplier nodes, "w:p" warehouse nodes} and links {"s:p>w"} (SupplyNetPy objects).
#   Example: a fire destroys half of W1's P1 stock at the start of period 5:
#       def fire():
#           yield ctx["env"].timeout(5 * ctx["L"] - ctx["env"].now)
#           node = ctx["nodes"]["W1:P1"]
#           node.inventory.destroy(node.inventory.level * 0.5, reason="fire")
#       ctx["env"].process(fire())
# =====================================================================================================

def extra_processes(ctx: dict) -> None:
    """Start SimPy processes for one-off events. Nothing happens in the base world."""
    return None
