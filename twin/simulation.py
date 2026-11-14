"""SupplyNetPy simulation of the network with the rolling planner in the loop.

HOW TO READ THIS FILE
  There is one function, `run_once()`, which simulates one run of one scenario. Inside it, in order:
    A. build the SupplyNetPy nodes (suppliers, warehouses), links (routes) and customer demands
    B. start a background process per supplier whose real capacity changes over time, and the world
       file's event processes (world.extra_processes)
    C. start the planning process: every period it reads the state, calls the planner, places orders
    D. start the recorder process: at the end of every period it writes down lost units, stock, etc.
    E. run the simulation clock to the end of the horizon
    F. read SupplyNetPy's statistics and turn them into this run's costs and service results

  SupplyNetPy runs on SimPy: "processes" are Python generators that `yield env.timeout(x)` to wait x days.

  Everything that is TRUE in the run (capacities, lead times, demand, prices, which orders suppliers accept)
  comes from the world file (world.py, or a scenario's edited copy), loaded by path. This file is only the
  mechanics and is not edited for a disruption.

SupplyNetPy nodes hold one product each, so the network is built per product (time unit = day):

  supplier node  "s:p"  for each offer: its real capacity in period t is c_t = world.offer_capacity, or
                        world.supplier_capacity when the offer has no own limit. The store holds one period
                        of output (the largest c_t) and produces c_t / period_days units a day in period t;
                        stock above c_t is removed at the start of period t, so it ships at most c_t
  warehouse node "w:p"  for each (warehouse, product) with demand; holding cost per day
  link "s:p>w"          for each route; lead time = world.lead_time(period of shipping) * period_days
                        (minus a small offset)
  demand node           one customer order per period at "w:p" of max(0, demand_mean + demand_sd x shock);
                        unmet units are lost

Timing inside period t (day t*L ... (t+1)*L, L = period length in days):
  t*L - 0.01   orders placed earlier arrive (lead times are shortened by 0.02 days for this)
  t*L + 0.01   the planner reads the state (inventory, orders in transit) and places this period's orders;
               the suppliers confirm them (world.confirm_orders) and refuse the rest
  t*L + 0.5L   customer order of the period (period 0: at day 0, served from the initial inventory)
The small offsets make the order of events unambiguous: deliveries land, then the planner looks, then
customers buy. Without them, events at exactly the same time could happen in any order.
"""
from __future__ import annotations

import math
import random
import warnings
from collections import defaultdict

import simpy
import SupplyNetPy.Components as scm

from . import models
from .planner import FixedPlanner, RollingPlanner
from .schema import Network

EPS = 1e-6          # keeps a supplier's store from ending a hair short of a full period's output
PLAN_OFFSET = 0.01  # days after the period start at which the planner runs
LEAD_OFFSET = 0.02  # days removed from each lead time so arrivals land before the planner runs
BIG = 1e12          # "unlimited" warehouse storage in the simulation (the LP handles warehouse caps)


def run_once(real: Network, world_path, planner: RollingPlanner | FixedPlanner, shocks: dict, run_seed: int,
             record: bool = False) -> dict:
    """Simulate one run.

    real        the dataset of the real world (base data, or a scenario's own data copy)
    world_path  the world file that says what is true (base world.py, or a scenario's edited copy)
    planner     decides the orders every period (it may believe something different from the world)
    shocks      pre-drawn demand shocks per product and period (demand.shocks)
    record      if True, also return the orders per supplier and period (used for run 1 only)
    """
    W = models.load(world_path)                             # the truth for this run
    L, H = real.period_days, real.params["horizon_periods"]
    env = simpy.Environment()                              # the simulation clock, in days
    routes = real.routes()
    offers_used = sorted({(s, p) for s, p, _ in routes})    # supplier-product pairs that can ship somewhere
    pairs = sorted(real.demand_pairs())                     # (warehouse, product) pairs with demand
    # This run's demand: the world's mean and sd per period, with the run's shared shocks.
    demand = {(w, p): [max(0.0, W.demand_mean(real, w, p, t) + W.demand_sd(real, w, p, t) * shocks[p][t])
                       for t in range(H)] for (w, p) in pairs}

    def real_cap(s, p, t):
        """Real capacity of supplier node s:p in period t: the offer's own limit, else the supplier's total."""
        c = W.offer_capacity(real, s, p, t)
        return W.supplier_capacity(real, s, t) if c is None else c

    caps = {(s, p): [real_cap(s, p, t) for t in range(H)] for (s, p) in offers_used}

    # ---- A. build the network
    nodes = []
    ref = {}                                               # (s, p) -> store size of a finite supplier node
    for (s, p) in offers_used:
        finite = [c for c in caps[(s, p)] if c is not None]
        if not finite:
            # No capacity in any period: SupplyNetPy's infinite supplier never runs out.
            nodes.append({"ID": f"{s}:{p}", "name": f"{s}:{p}", "node_type": "infinite_supplier",
                          "raw_material": scm.RawMaterial(f"RM_{s}_{p}", p, 1, 1, 0, real.offers[(s, p)]["price"]),
                          "logging": False, "rng": random.Random(f"{run_seed}-{s}-{p}")})
            continue
        # Finite supplier: its store holds one period of output (the largest real capacity) and starts full;
        # it produces cap / L units per day, so it can ship about `cap` units per period. A period without a
        # limit (None) among limited ones is treated as the largest limit.
        cap = ref[(s, p)] = max(finite)
        nodes.append({"ID": f"{s}:{p}", "name": f"{s}:{p}", "node_type": "supplier",
                      "capacity": cap, "initial_level": cap, "inventory_holding_cost": 0,
                      "raw_material": scm.RawMaterial(f"RM_{s}_{p}", p, extraction_quantity=cap / L + EPS,
                                                      extraction_time=1, mining_cost=0,
                                                      cost=max(real.offers[(s, p)]["price"], 1e-9)),
                      "logging": False, "rng": random.Random(f"{run_seed}-{s}-{p}")})
    for (w, p) in pairs:
        # Warehouse-product node. It has no replenishment policy of its own: the planner places its orders.
        # Holding cost is given per period in the data, SupplyNetPy wants it per day, hence / L.
        nodes.append({"ID": f"{w}:{p}", "name": f"{w}:{p}", "node_type": "distributor",
                      "capacity": BIG, "initial_level": W.initial_inventory(real, w, p),
                      "inventory_holding_cost": W.holding_cost(real, p) / L,
                      "replenishment_policy": None, "policy_param": None,
                      "product_sell_price": 0, "product_buy_price": 0, "logging": False,
                      "rng": random.Random(f"{run_seed}-{w}-{p}")})
    # One link per route. SupplyNetPy asks the link for its lead time each time it ships, so the lambda reads
    # the world's lead time for the period of shipping (`s=s, w=w` freezes each link's own lane).
    links = [{"ID": f"{s}:{p}>{w}", "source": f"{s}:{p}", "sink": f"{w}:{p}", "cost": 0,
              "lead_time": (lambda s=s, w=w: W.lead_time(real, s, w, min(int(env.now // L), H - 1)) * L
                            - LEAD_OFFSET)}
             for s, p, w in routes]

    # SupplyNetPy calls these customer functions once while building the network (to check them), so they
    # must not keep hidden state; both are written as functions of the clock instead.
    def arrival():  # next order at the middle of the next period (stateless: a function of the clock)
        return (math.floor(env.now / L) + 1.5) * L - env.now

    demands = []
    for (w, p) in pairs:
        series = demand[(w, p)]
        # The order size is this period's pre-drawn demand. SupplyNetPy rejects zero-unit orders, so a zero
        # draw becomes 1e-6 units (negligible). consume_available: customers take what is in stock and
        # the rest of the order is recorded as lost.
        demands.append({"ID": f"D:{w}:{p}", "name": f"customers {w}:{p}", "demand_node": f"{w}:{p}",
                        "order_arrival_model": arrival,
                        "order_quantity_model": (lambda s=series: max(s[min(int(env.now // L), H - 1)], 1e-6)),
                        "consume_available": True, "logging": False})
    with warnings.catch_warnings():
        # SupplyNetPy warns that a warehouse with "unlimited" storage could order more than a supplier holds;
        # the planner never does, so the warning is silenced.
        warnings.simplefilter("ignore")
        net = scm.create_sc_net(nodes, links, demands, env=env)

    # ---- B. real capacity over time (production rate per day), and the world's one-off events
    def capacity_process(s, p):
        """At the start of each period, set this supplier's production to the period's real capacity."""
        node = net["nodes"][f"{s}:{p}"]
        rm = node.raw_material
        base = rm.extraction_quantity
        cap = ref[(s, p)]
        for t in range(H):
            yield env.timeout(max(t * L - env.now, 0))     # wait until period t starts
            c = caps[(s, p)][t]
            f = 1.0 if c is None else c / cap
            rm.extraction_quantity = base * f
            # A supplier can ship at most its real capacity in the period: trim stock above it
            # (output it could not have produced; no cost to the buyer).
            if f < 1:
                excess = node.inventory.level - cap * f
                if excess > 1e-9:
                    node.inventory.destroy(excess, reason="capacity loss")

    # Only suppliers whose real capacity changes at some point need this process.
    for (s, p), cap in ref.items():
        if any(c is not None and c != cap for c in caps[(s, p)]):
            env.process(capacity_process(s, p))
    W.extra_processes({"env": env, "L": L, "H": H, "net": real, "nodes": net["nodes"], "links": net["links"]})

    # Book-keeping shared by the processes below.
    placed: dict[str, list[list[float]]] = defaultdict(list)   # link -> [[expected period, qty, order period], ...]
    plan_log = defaultdict(float)                               # (supplier, period) -> ordered
    requested: dict[int, dict] = defaultdict(dict)              # period -> the planner's orders, before confirmation
    trace = {k: [0.0] * H for k in ("inventory", "lost", "received", "demand", "refused")}

    def outstanding(t: int) -> dict:
        """Orders placed but not yet received, by expected arrival period: {(w, p, period): units}.

        SupplyNetPy only reports how much has arrived on each link in total, so the units received are
        matched against the orders oldest first. An order that is late (still missing after its expected
        period, e.g. waiting at a disrupted supplier) is assumed to arrive next period.
        """
        pipe = defaultdict(float)
        for lid, orders in placed.items():
            left = net["links"][lid].stats.fulfillment_received[1]   # units received so far on this link
            s_p, w = lid.split(">")
            p = s_p.split(":")[1]
            for exp, q, _ in orders:       # FIFO: the oldest orders arrive first
                take = min(q, left)
                left -= take
                rest = q - take
                if rest > 1e-9:
                    pipe[(w, p, max(exp, t + 1))] += rest
        return pipe

    # ---- C. the planning process: the optimization model runs inside the simulation
    def planning():
        for t in range(H):
            yield env.timeout(t * L + PLAN_OFFSET - env.now)    # just after this period's deliveries
            inv = {(w, p): float(net["nodes"][f"{w}:{p}"].inventory.level) for (w, p) in pairs}
            orders = planner.plan(t, inv, outstanding(t))
            requested[t] = dict(orders)       # kept so "do nothing" can replay the nominal plan exactly
            # The real suppliers confirm what they can this period (world.confirm_orders).
            orders, refused = W.confirm_orders(real, t, orders)
            trace["refused"][t] = refused
            for (s, p, w), q in orders.items():
                lid = f"{s}:{p}>{w}"
                link = net["links"][lid]
                # Place the order on the chosen link. SupplyNetPy then handles everything: the supplier
                # ships when it has the units, and they arrive after the link's lead time.
                env.process(net["nodes"][f"{w}:{p}"].process_order(link, q))
                placed[lid].append([t + W.lead_time(real, s, w, t), q, t])
                plan_log[(s, t)] += q

    # ---- D. the recorder process: per-period results for the figures
    def recorder():
        prev = {"lost": 0.0, "received": 0.0, "demand": 0.0}
        for t in range(H):
            yield env.timeout((t + 1) * L - 0.005 - env.now)   # just before the period ends
            W = [net["nodes"][f"{w}:{p}"] for (w, p) in pairs]
            lost = sum(n.stats.lost_sales[1] for n in W)
            dem = sum(n.stats.demand_received[1] for n in W) + lost
            recv = sum(n.stats.fulfillment_received[1] for n in W)
            trace["inventory"][t] = sum(float(n.inventory.level) for n in W)
            # SupplyNetPy counters are running totals, so this period's value = total now - total before.
            for k, v in (("lost", lost), ("received", recv), ("demand", dem)):
                trace[k][t] = v - prev[k]
                prev[k] = v

    # ---- E. run the clock to the end of the horizon
    env.process(planning())
    env.process(recorder())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scm.simulate_sc_net(net, H * L, logging=False)

    # ---- F. per-run results from SupplyNetPy's statistics
    # Purchase cost counts only units that actually arrived, at the price (+ transport) of the period they
    # were ordered in. Received units are matched to orders oldest first, as in `outstanding`.
    purchase, by_supplier = 0.0, defaultdict(float)
    for s, p, w in routes:
        lid = f"{s}:{p}>{w}"
        recv = float(net["links"][lid].stats.fulfillment_received[1])
        by_supplier[s] += recv
        left = recv
        for _, q, t in placed.get(lid, []):
            take = min(q, left)
            left -= take
            purchase += take * (W.unit_price(real, s, p, t) + W.transport_cost(real, s, w, t))
    lost_by_p, dem_by_p, lost_by_w, dem_by_w = (defaultdict(float) for _ in range(4))
    holding = 0.0
    for (w, p) in pairs:
        node = net["nodes"][f"{w}:{p}"]
        lost = float(node.stats.lost_sales[1])
        dem = float(node.stats.demand_received[1]) + lost   # lost units are not in demand_received
        lost_by_p[p] += lost; dem_by_p[p] += dem; lost_by_w[w] += lost; dem_by_w[w] += dem
        holding += float(node.stats.inventory_carry_cost)
    lost, dem = sum(lost_by_p.values()), sum(dem_by_p.values())
    penalty = sum(lost_by_p[p] * W.lost_sale_penalty(real, p) for p in lost_by_p)
    out = {"purchase_cost": purchase, "holding_cost": holding, "lost_units": lost, "lost_cost": penalty,
           "overall_cost": purchase + holding + penalty, "demand_units": dem,
           "refused_units": sum(trace["refused"]),
           "fill_rate": 1 - lost / dem if dem else 1.0,
           "received_by_supplier": dict(by_supplier),
           "lost_by_product": dict(lost_by_p), "demand_by_product": dict(dem_by_p),
           "lost_by_warehouse": dict(lost_by_w), "demand_by_warehouse": dict(dem_by_w),
           "trace": trace,
           "orders_requested": dict(requested)}   # used by scenarios.py, removed before aggregation
    if record:
        out["orders_by_supplier_period"] = {f"{s}|{t}": q for (s, t), q in plan_log.items()}
    return out
