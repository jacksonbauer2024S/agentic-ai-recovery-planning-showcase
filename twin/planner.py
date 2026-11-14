"""Planners: who decides the orders each period.

HOW TO READ THIS FILE
  The simulation (simulation.py) calls `plan(t, inventory, pipeline)` at the start of every period with
  the current state: stock on hand and orders still on their way.

  RollingPlanner  asks `view(t)` which model file and which dataset to use in period t, solves that
                  model's LP for the next `lookahead_periods` (optimization_engine.solve_window) and
                  returns only this period's orders. Next period it does the same from the new state.
  FixedPlanner    the "do nothing" planner: replays a given order plan and never reacts.

The planner never sees future actual demand: the forecast is part of the model file (demand_forecast).
"""
from __future__ import annotations

from typing import Callable

from . import models
from .schema import Network


class RollingPlanner:
    def __init__(self, view: Callable[[int], tuple[str, Network]]):
        # view(t) -> (path of the optimization_engine.py to use, Network it plans on).
        # scenarios.py decides: the base model for nominal, the edited model once a disruption is known.
        self.view = view
        self.log: list[dict] = []   # one entry per period: objective and total ordered

    def plan(self, t: int, inventory: dict, pipeline: dict) -> dict:
        """Return this period's orders {(supplier, product, warehouse): units}."""
        engine_path, net = self.view(t)
        out = models.load(engine_path).solve_window(net, t, inventory, pipeline)
        self.log.append({"period": t, "objective": out["objective"], "ordered": sum(out["orders"].values())})
        return out["orders"]


class FixedPlanner:
    """The "do nothing" planner: replays a given order plan and never reacts to the state.

    scenarios.py gives it the orders the nominal scenario placed in the same run, so "do nothing" means
    "keep executing the plan made for normal conditions". The real suppliers still confirm only what they
    can (world.confirm_orders), so during a disruption part of these orders may be refused.
    """

    def __init__(self, orders_by_period: dict[int, dict]):
        self.orders_by_period = orders_by_period   # {period: {(s, p, w): units}}
        self.log: list[dict] = []

    def plan(self, t: int, inventory: dict, pipeline: dict) -> dict:
        orders = dict(self.orders_by_period.get(t, {}))
        self.log.append({"period": t, "objective": None, "ordered": sum(orders.values())})
        return orders
