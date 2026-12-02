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
# ---------------------------------------------------------------------------------------------------------
# READING GUIDE (comments only; nothing here changes the model)
#
# Who calls this file:  simulation.py -> planner.py RollingPlanner.plan(t, ...) -> solve_window(net, t0=t, ...)
#   once per simulated period. The planner acts only on the orders for period t0, then the simulation moves
#   one period forward and calls solve_window again from the new state ("rolling horizon").
#
# Time:  k is a period number on the same clock as the simulation's t (0 = first period of the horizon).
#   t0 = "now" (the simulation's current t). K = [t0, t0+1, ..., t0+H-1] = the periods the planner looks at.
#   Periods are weeks in datasets/small and days in the medium datasets. k may run past the horizon near the
#   end of a run; that is intended (the planner simply looks a little beyond the last period).
#
# Letters:  s supplier, p product, w warehouse, k period, H lookahead length, net the dataset (schema.Network)
#
# Belief vs. truth:  every function below is what the PLANNER believes. What really happens is in world.py,
#   which has functions with the same names (written with t). A disruption usually edits both files the same
#   way; they differ only when the planner learns late or believes something wrong.
# ---------------------------------------------------------------------------------------------------------
from __future__ import annotations

import highspy                     # Python interface of the HiGHS LP solver

from twin.schema import Network

INF = highspy.kHighsInf            # HiGHS's "infinity", used as "no upper bound" on a variable


# =====================================================================================================
# SECTION 1. PARAMETERS (the planner's beliefs). Base: read from the dataset, the same in every period.
#   net  the network (dataset) the planner uses     k  the period the value applies to (0 = first period)
#   Return None for a capacity to mean "no limit".
# =====================================================================================================
# In the base model every function ignores k and just reads the dataset, so values are constant over time.
# A disruption edit typically adds an "if <who> and <first> <= k <= <last>:" branch to one of them.

def unit_price(net: Network, s: str, p: str, k: int) -> float:
    """Price per unit of product p bought from supplier s in period k."""
    # from supplier_products.csv, column unit_price
    return net.offers[(s, p)]["price"]


def transport_cost(net: Network, s: str, w: str, k: int) -> float:
    """Transport cost per unit on lane s -> w for an order placed in period k."""
    # from lanes.csv, column transport_cost_per_unit
    return net.lanes[(s, w)]["transport"]


def lead_time(net: Network, s: str, w: str, k: int) -> int:
    """Lead time in periods (whole number >= 1) of an order placed on lane s -> w in period k."""
    # from lanes.csv, column lead_time_periods. Note: k is the ORDER period, so an order placed in k arrives at
    # the start of period k + lead_time(...). A delay edited in for k >= 5 does not affect orders already placed.
    return net.lanes[(s, w)]["lead"]


def demand_forecast(net: Network, w: str, p: str, k: int) -> float:
    """Demand the planner plans for at warehouse w, product p, period k: mean + safety factor x sd."""
    # The planner never sees the random demand the simulation draws; it plans for a buffered average instead.
    # planning_safety_factor comes from params.json (1.0 in every dataset), so this is mean + 1 sd.
    d = net.demand[(w, p)]
    return d["mean"] + net.params.get("planning_safety_factor", 0.0) * d["sd"]


def holding_cost(net: Network, p: str) -> float:
    """Cost of holding one unit of product p for one period."""
    # from products.csv. No k argument: this cost cannot change over time without editing section 3.
    return net.products[p]["holding"]


def lost_sale_penalty(net: Network, p: str) -> float:
    """Penalty per unit of product p demand that is not served."""
    # from products.csv. No k argument (same remark as holding_cost). In every dataset it is larger than
    # price + transport, so the LP always prefers buying to losing a sale when capacity allows.
    return net.products[p]["penalty"]


def offer_capacity(net: Network, s: str, p: str, k: int) -> float | None:
    """Most units of product p supplier s can supply in period k (None = no product-specific limit)."""
    # from supplier_products.csv, column capacity_per_period (blank in the CSV -> None here).
    # Limits the units of p ORDERED from s in period k, summed over all warehouses.
    cap = net.offers[(s, p)]["capacity"]
    # DISRUPTION EDIT: strike at Plant 2117 escalates - output falls 25% in periods 10-16, 50% in 17-23, 75% in 24-30
    if s == "PL2117" and cap is not None:
        if 10 <= k <= 16:
            return cap * (1 - 25 / 100)
        if 17 <= k <= 23:
            return cap * (1 - 50 / 100)
        if 24 <= k <= 30:
            return cap * (1 - 75 / 100)
    return cap


def supplier_capacity(net: Network, s: str, k: int) -> float | None:
    """Most units supplier s can supply in period k over all its products (None = no shared limit)."""
    # from suppliers.csv, column total_capacity_per_period (blank -> None).
    # Limits everything ordered from s in period k, summed over all products and warehouses.
    cap = net.suppliers[s]["total_capacity"]
    # DISRUPTION EDIT: strike at Plant 2117 escalates - output falls 25% in periods 10-16, 50% in 17-23, 75% in 24-30
    if s == "PL2117" and cap is not None:
        if 10 <= k <= 16:
            return cap * (1 - 25 / 100)
        if 17 <= k <= 23:
            return cap * (1 - 50 / 100)
        if 24 <= k <= 30:
            return cap * (1 - 75 / 100)
    return cap


def warehouse_capacity(net: Network, w: str, k: int) -> float | None:
    """Most units warehouse w can hold at the end of period k (None = no limit)."""
    # from warehouses.csv, column capacity (blank -> None). Limits the stock left at the END of period k.
    return net.warehouses[w]["capacity"]


def route_available(net: Network, s: str, p: str, w: str, k: int) -> bool:
    """Whether product p can be ordered from supplier s for warehouse w in period k."""
    # Every route the dataset defines is open in the base model. Returning False removes the order variable
    # x[s,p,w,k] entirely (used for lane closures, outages, bans).
    return True


# =====================================================================================================
# SECTION 2. EXTRA CONSTRAINTS. Base: none.
#   Add constraints that are not a parameter change, for example "at most 30% of P1 from region X".
#   h is the highspy model; x, I, u are dicts of its variables (keys below); K the window periods.
#   Use only keys that exist (an x key exists only where an order can arrive inside the window).
#   Give every constraint a name: h.addConstr(expr <= value, name="...") so infeasibility can be explained.
# =====================================================================================================
# Called near the end of solve_window, after all standard constraints exist and just before solving.
# Example (from AGENT_GUIDE.md), "S2 ships at most 20 units per period in total":
#     for k in K:
#         vs = [v for (s, p, w, kk), v in x.items() if s == "S2" and kk == k]
#         if vs:
#             h.addConstr(sum(vs) <= 20, name=f"s2_limit[{k}]")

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
        # passing all three to super() puts them in self.args, so a re-created copy keeps them
        super().__init__(t0, status, conflict)
        self.t0, self.status, self.conflict = t0, status, conflict

    def __str__(self) -> str:
        # e.g. "planning LP has no solution at period 4 (Infeasible); conflicting constraints: s2_limit[4], ..."
        shown = ", ".join(self.conflict[:20]) + (" ..." if len(self.conflict) > 20 else "")
        return (f"planning LP has no solution at period {self.t0} ({self.status}); conflicting constraints: "
                f"{shown or 'not identified'}")


def solve_window(net: Network, t0: int, inventory: dict, pipeline: dict) -> dict:
    """Solve the window starting at t0; return {"orders": {(s,p,w): units for t0}, "objective", "status"}.

    inventory  {(w,p): units on hand now}
    pipeline   {(w,p,k): units arriving at the start of period k > t0 from orders already placed}
    """
    # ---- the window
    # Example (datasets/small, H = 4): at t0 = 5 the planner looks at K = [5, 6, 7, 8] and end = 8.
    H = net.params["lookahead_periods"]
    K = list(range(t0, t0 + H))         # the periods of this window
    end = K[-1]                         # last period of the window
    pairs = net.demand_pairs()          # (w, p) pairs with demand

    # A fresh, empty LP for this one window (nothing is carried over from the previous period's LP).
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)     # no solver log on screen

    # ---- variables (created in a fixed order, so the model and its solution are reproducible)
    # Each addVariable call creates one LP column with its bounds and its cost in the objective ("obj").
    # The objective is therefore built up here, one cost per variable; there is no separate objective step.

    # x: order quantities. One variable per route and period, but only when
    #   (a) the route is open in period k, and
    #   (b) the order would arrive inside the window (k + lead <= end). An order arriving after the window
    #       would bring cost without any benefit the LP can see, so it is never created.
    # Consequence: x exists only for the first few periods of the window on long lanes, and with lead >= 1
    # there is never an order that arrives in t0 itself (period t0's demand is served from stock on hand).
    # Cost per unit ordered = purchase price + transport.
    x = {}
    for (s, p, w) in net.routes():      # routes = offer (s,p) + lane (s,w) + demand for p at w
        for k in K:
            if route_available(net, s, p, w, k) and k + lead_time(net, s, w, k) <= end:
                x[(s, p, w, k)] = h.addVariable(lb=0, ub=INF,
                                                obj=unit_price(net, s, p, k) + transport_cost(net, s, w, k),
                                                name=f"x[{s},{p},{w},{k}]")
    # fc: the demand the planner plans for, per warehouse, product and period (a number, not a variable)
    fc = {(w, p, k): demand_forecast(net, w, p, k) for (w, p) in pairs for k in K}
    # I: stock left at the end of period k. Cost = holding cost per unit per period.
    I = {(w, p, k): h.addVariable(lb=0, ub=INF, obj=holding_cost(net, p), name=f"I[{w},{p},{k}]")
         for (w, p) in pairs for k in K}
    # u: demand the planner accepts to lose in period k. Cost = lost-sale penalty per unit.
    # Upper bound = the forecast (cannot lose more than the demand). Because u can absorb all demand, the LP
    # always has a solution unless an edit adds an impossible constraint.
    u = {(w, p, k): h.addVariable(lb=0, ub=max(fc[(w, p, k)], 0.0), obj=lost_sale_penalty(net, p),
                                  name=f"u[{w},{p},{k}]")
         for (w, p) in pairs for k in K}

    # ---- inventory balance, one constraint per (w, p, k)
    # Step 1: for each (w, p, k), collect the order variables that ARRIVE in period k.
    # An order placed in k on lane (s, w) arrives in k + lead_time; condition (b) above guarantees that this
    # arrival period is inside the window, so the key always exists in `arrivals`.
    arrivals = {key: [] for key in I}           # (w, p, k) -> order variables that arrive then
    for (s, p, w, k), var in x.items():
        arrivals[(w, p, k + lead_time(net, s, w, k))].append(var)
    # Step 2: write the balance for every period of the window. In words:
    #   stock at end of k = stock at end of k-1 + new orders arriving + earlier orders arriving
    #                       - planned demand + lost demand
    # (adding u back means: demand that is lost does not have to come out of stock).
    # Rearranged so that variables are on the left and known numbers on the right:
    #   I[k] - I[k-1] - arrivals[k] - u[k] = pipeline[k] (+ stock on hand, first period only) - forecast[k]
    # For the first period (j == 0) there is no I[k-1] variable: the stock on hand now plays that role and
    # moves to the right-hand side as a known number.
    for (w, p) in pairs:
        for j, k in enumerate(K):       # j = position in the window (0 = t0), k = period number
            known = pipeline.get((w, p, k), 0.0) + (inventory.get((w, p), 0.0) if j == 0 else 0.0)
            expr = I[(w, p, k)] - u[(w, p, k)] - sum(arrivals[(w, p, k)])
            if j > 0:
                expr = expr - I[(w, p, K[j - 1])]
            h.addConstr(expr == known - fc[(w, p, k)], name=f"balance[{w},{p},{k}]")

    # ---- capacities
    # Group the order variables two ways:
    #   by_offer[(s, p, k)] = orders of product p from supplier s in period k (all warehouses)
    #   by_supp[(s, k)]     = all orders from supplier s in period k (all products and warehouses)
    by_offer, by_supp = {}, {}
    for (s, p, w, k), var in x.items():
        by_offer.setdefault((s, p, k), []).append(var)
        by_supp.setdefault((s, k), []).append(var)
    # Per-product limit of a supplier (skipped when the parameter returns None)
    for (s, p, k), vs in by_offer.items():
        cap = offer_capacity(net, s, p, k)
        if cap is not None:
            h.addConstr(sum(vs) <= cap, name=f"offer_cap[{s},{p},{k}]")
    # Shared limit of a supplier over all its products (skipped when None)
    for (s, k), vs in by_supp.items():
        cap = supplier_capacity(net, s, k)
        if cap is not None:
            h.addConstr(sum(vs) <= cap, name=f"supplier_cap[{s},{k}]")
    # Storage limit of a warehouse: total end-of-period stock over its products (skipped when None or when the
    # warehouse has no demand pairs, i.e. no inventory variables)
    for w in net.warehouses:
        for k in K:
            cap = warehouse_capacity(net, w, k)
            vs = [I[(w2, p, k)] for (w2, p) in pairs if w2 == w]
            if cap is not None and vs:
                h.addConstr(sum(vs) <= cap, name=f"warehouse_cap[{w},{k}]")

    # ---- section 2 hook, then solve
    extra_constraints(h, x, I, u, net, K)
    h.run()                             # HiGHS minimizes the objective (its default sense)
    status = h.modelStatusToString(h.getModelStatus())
    # Anything other than "Optimal" stops the run. Usually that means "Infeasible" after an edit, but an
    # "Unbounded" model (for example a negative price with no capacity) lands here too; the message shows which.
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise InfeasibleModel(t0, status, _conflict(h))

    # ---- keep only this period's orders (values below 1e-6 are solver noise)
    # The LP planned orders for every period of the window, but only the k == t0 ones are placed. The rest
    # were a plan to make today's decision sensible; next period the LP is rebuilt and solved again.
    # var.index is the variable's column number, used to look up its value in the solution vector.
    vals = h.getSolution().col_value
    orders = {(s, p, w): float(vals[var.index]) for (s, p, w, k), var in x.items()
              if k == t0 and vals[var.index] > 1e-6}
    return {"orders": orders, "objective": float(h.getInfo().objective_function_value), "status": status}


def _conflict(h: highspy.Highs) -> list[str]:
    """Names in an irreducible infeasible subset: constraints, and variables whose bounds take part
    (empty if HiGHS cannot find one)."""
    # An IIS is a smallest set of constraints (and variable bounds) that cannot all hold together. Removing any
    # one of them makes the rest feasible, so it points straight at the conflicting rules. This is why every
    # constraint above, and in section 2, is given a readable name.
    try:
        iis = highspy.HighsIis()
        h.getIis(iis)
        rows = [h.getRowName(int(i))[1] for i in iis.row_index]                      # constraint names
        cols = [f"bounds of {h.getColName(int(j))[1]}" for j in iis.col_index]       # variable names
        return rows + cols
    except Exception:          # IIS support differs between HiGHS versions; the error message still says why
        return []
