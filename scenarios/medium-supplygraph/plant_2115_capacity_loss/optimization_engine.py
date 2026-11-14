"""Procurement LP for one planning window: what the PLANNER believes and decides.

THIS FILE IS EDITED BY THE MODELER AGENT (one edited copy per disruption scenario, see AGENT_GUIDE.md).
The base copy in twin/ is the nominal model and is never edited for a disruption; a scenario folder holds an
edited copy, and the twin uses that copy only after the disruption is known (template: known_from_period).

HOW TO READ THIS FILE
  Section 1  PARAMETERS        one small function per model input, as the planner believes it, per period k.
                               Most disruptions are an edit here (for example a capacity that drops in k = 3..8).
  Section 2  EXTRA CONSTRAINTS a hook for constraints that are not a parameter change (empty by default).
  Section 3  THE MODEL         solve_window(): builds variables, objective and constraints from sections 1-2
                               with named highspy variables, solves with HiGHS, returns this period's orders.

The model (window K = t0 .. t0+H-1, H = lookahead_periods; routes r = (s, p, w))
  Variables   x[s,p,w,k] >= 0   units ordered on route (s,p,w) at the start of period k, arrive at k + lead(s,w,k)
              I[w,p,k]   >= 0   inventory at the end of period k
              u[w,p,k]   in [0, forecast]  lost sales
  Objective   min  sum (unit_price + transport_cost) x  +  sum holding_cost I  +  sum lost_sale_penalty u
  Balance     I[w,p,k] = I[w,p,k-1] + sum_s x[s,p,w,k-lead] + pipeline[w,p,k] - forecast[w,p,k] + u[w,p,k]
              with I[w,p,t0-1] = stock on hand now
  Capacity    sum_w x[s,p,w,k]      <= offer_capacity(s,p,k)     (when not None)
              sum_{p,w} x[s,p,w,k]  <= supplier_capacity(s,k)    (when not None)
              sum_p I[w,p,k]        <= warehouse_capacity(w,k)   (when not None)
  Orders exist only on available routes and only when they arrive inside the window.

Lost sales u make the model always feasible as written. An edit that adds constraints can make it infeasible:
solve_window then raises InfeasibleModel with the names of the conflicting constraints (HiGHS IIS), and the
twin reports it instead of relaxing anything.
"""
from __future__ import annotations

import highspy

from twin.schema import Network

INF = highspy.kHighsInf


# =====================================================================================================
# SECTION 1. PARAMETERS (the planner's beliefs). Base: read from the dataset, the same in every period.
#   net  the network (dataset) the planner uses     k  the period the value applies to (0 = first period)
#   Return None for a capacity to mean "no limit".
# =====================================================================================================

def unit_price(net: Network, s: str, p: str, k: int) -> float:
    """Price per unit of product p bought from supplier s in period k."""
    return net.offers[(s, p)]["price"]


def transport_cost(net: Network, s: str, w: str, k: int) -> float:
    """Transport cost per unit on lane s -> w for an order placed in period k."""
    return net.lanes[(s, w)]["transport"]


def lead_time(net: Network, s: str, w: str, k: int) -> int:
    """Lead time in periods (whole number >= 1) of an order placed on lane s -> w in period k."""
    return net.lanes[(s, w)]["lead"]


def demand_forecast(net: Network, w: str, p: str, k: int) -> float:
    """Demand the planner plans for at warehouse w, product p, period k: mean + safety factor x sd."""
    d = net.demand[(w, p)]
    return d["mean"] + net.params.get("planning_safety_factor", 0.0) * d["sd"]


def holding_cost(net: Network, p: str) -> float:
    """Cost of holding one unit of product p for one period."""
    return net.products[p]["holding"]


def lost_sale_penalty(net: Network, p: str) -> float:
    """Penalty per unit of product p demand that is not served."""
    return net.products[p]["penalty"]


def offer_capacity(net: Network, s: str, p: str, k: int) -> float | None:
    """Most units of product p supplier s can supply in period k (None = no product-specific limit)."""
    cap = net.offers[(s, p)]["capacity"]
    # DISRUPTION EDIT (Plant 2115 capacity loss; the planner believes): all products of PL2115 lose 60% in periods 14-34
    if cap is not None and s == "PL2115" and 14 <= k <= 34:
        return cap * (1 - 60 / 100)
    return cap


def supplier_capacity(net: Network, s: str, k: int) -> float | None:
    """Most units supplier s can supply in period k over all its products (None = no shared limit)."""
    cap = net.suppliers[s]["total_capacity"]
    # DISRUPTION EDIT (Plant 2115 capacity loss; the planner believes): PL2115 loses 60% of its total in periods 14-34
    if cap is not None and s == "PL2115" and 14 <= k <= 34:
        return cap * (1 - 60 / 100)
    return cap


def warehouse_capacity(net: Network, w: str, k: int) -> float | None:
    """Most units warehouse w can hold at the end of period k (None = no limit)."""
    return net.warehouses[w]["capacity"]


def route_available(net: Network, s: str, p: str, w: str, k: int) -> bool:
    """Whether product p can be ordered from supplier s for warehouse w in period k."""
    return True


# =====================================================================================================
# SECTION 2. EXTRA CONSTRAINTS. Base: none.
#   Add constraints that are not a parameter change, for example "at most 30% of P1 from region X".
#   h is the highspy model; x, I, u are dicts of its variables (keys below); K the window periods.
#   Use only keys that exist (an x key exists only where an order can arrive inside the window).
#   Give every constraint a name: h.addConstr(expr <= value, name="...") so infeasibility can be explained.
# =====================================================================================================

def extra_constraints(h: highspy.Highs, x: dict, I: dict, u: dict, net: Network, K: list[int]) -> None:
    """x[(s,p,w,k)], I[(w,p,k)], u[(w,p,k)] -> highspy variables. Nothing to add in the base model."""
    return None


# =====================================================================================================
# SECTION 3. THE MODEL. Usually not edited for a disruption: it is built from sections 1 and 2.
# =====================================================================================================

class InfeasibleModel(RuntimeError):
    """The edited model has no solution; .conflict lists the names of constraints that cannot all hold.

    The constructor arguments are kept as the exception's args, because SimPy re-creates an exception raised
    inside a process as type(e)(*e.args)."""

    def __init__(self, t0: int, status: str, conflict: list[str]):
        super().__init__(t0, status, conflict)
        self.t0, self.status, self.conflict = t0, status, conflict

    def __str__(self) -> str:
        shown = ", ".join(self.conflict[:20]) + (" ..." if len(self.conflict) > 20 else "")
        return (f"planning LP has no solution at period {self.t0} ({self.status}); conflicting constraints: "
                f"{shown or 'not identified'}")


def solve_window(net: Network, t0: int, inventory: dict, pipeline: dict) -> dict:
    """Solve the window starting at t0; return {"orders": {(s,p,w): units for t0}, "objective", "status"}.

    inventory  {(w,p): units on hand now}
    pipeline   {(w,p,k): units arriving at the start of period k > t0 from orders already placed}
    """
    H = net.params["lookahead_periods"]
    K = list(range(t0, t0 + H))         # the periods of this window
    end = K[-1]
    pairs = net.demand_pairs()          # (w, p) pairs with demand

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)     # no solver log on screen

    # ---- variables (created in a fixed order, so the model and its solution are reproducible)
    x = {}
    for (s, p, w) in net.routes():
        for k in K:
            if route_available(net, s, p, w, k) and k + lead_time(net, s, w, k) <= end:
                x[(s, p, w, k)] = h.addVariable(lb=0, ub=INF,
                                                obj=unit_price(net, s, p, k) + transport_cost(net, s, w, k),
                                                name=f"x[{s},{p},{w},{k}]")
    fc = {(w, p, k): demand_forecast(net, w, p, k) for (w, p) in pairs for k in K}
    I = {(w, p, k): h.addVariable(lb=0, ub=INF, obj=holding_cost(net, p), name=f"I[{w},{p},{k}]")
         for (w, p) in pairs for k in K}
    u = {(w, p, k): h.addVariable(lb=0, ub=max(fc[(w, p, k)], 0.0), obj=lost_sale_penalty(net, p),
                                  name=f"u[{w},{p},{k}]")
         for (w, p) in pairs for k in K}

    # ---- inventory balance, one constraint per (w, p, k)
    arrivals = {key: [] for key in I}           # (w, p, k) -> order variables that arrive then
    for (s, p, w, k), var in x.items():
        arrivals[(w, p, k + lead_time(net, s, w, k))].append(var)
    for (w, p) in pairs:
        for j, k in enumerate(K):
            known = pipeline.get((w, p, k), 0.0) + (inventory.get((w, p), 0.0) if j == 0 else 0.0)
            expr = I[(w, p, k)] - u[(w, p, k)] - sum(arrivals[(w, p, k)])
            if j > 0:
                expr = expr - I[(w, p, K[j - 1])]
            h.addConstr(expr == known - fc[(w, p, k)], name=f"balance[{w},{p},{k}]")

    # ---- capacities
    by_offer, by_supp = {}, {}
    for (s, p, w, k), var in x.items():
        by_offer.setdefault((s, p, k), []).append(var)
        by_supp.setdefault((s, k), []).append(var)
    for (s, p, k), vs in by_offer.items():
        cap = offer_capacity(net, s, p, k)
        if cap is not None:
            h.addConstr(sum(vs) <= cap, name=f"offer_cap[{s},{p},{k}]")
    for (s, k), vs in by_supp.items():
        cap = supplier_capacity(net, s, k)
        if cap is not None:
            h.addConstr(sum(vs) <= cap, name=f"supplier_cap[{s},{k}]")
    for w in net.warehouses:
        for k in K:
            cap = warehouse_capacity(net, w, k)
            vs = [I[(w2, p, k)] for (w2, p) in pairs if w2 == w]
            if cap is not None and vs:
                h.addConstr(sum(vs) <= cap, name=f"warehouse_cap[{w},{k}]")

    # ---- section 2 hook, then solve
    extra_constraints(h, x, I, u, net, K)
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise InfeasibleModel(t0, status, _conflict(h))

    # ---- keep only this period's orders (values below 1e-6 are solver noise)
    vals = h.getSolution().col_value
    orders = {(s, p, w): float(vals[var.index]) for (s, p, w, k), var in x.items()
              if k == t0 and vals[var.index] > 1e-6}
    return {"orders": orders, "objective": float(h.getInfo().objective_function_value), "status": status}


def _conflict(h: highspy.Highs) -> list[str]:
    """Names in an irreducible infeasible subset: constraints, and variables whose bounds take part
    (empty if HiGHS cannot find one)."""
    try:
        iis = highspy.HighsIis()
        h.getIis(iis)
        rows = [h.getRowName(int(i))[1] for i in iis.row_index]
        cols = [f"bounds of {h.getColName(int(j))[1]}" for j in iis.col_index]
        return rows + cols
    except Exception:          # IIS support differs between HiGHS versions; the error message still says why
        return []
