"""Loading the editable model files (optimization_engine.py, world.py) and scenario folders.

HOW TO READ THIS FILE
  The twin always runs two versions of the model files: the BASE copies in twin/ (nominal) and the edited
  copies in a scenario folder (the disruption). They cannot both be imported as "twin.optimization_engine",
  so `load()` imports a file by its path under a name made from its content hash. The same content is
  loaded once per process; a changed file gets a new name, so an edited file is never confused with the base.

A scenario folder (written by the modeler agent, or by `python -m twin.cli new`) looks like:
  scenarios/<dataset>/<name>/
      template.json            the confirmed disruption description (fields below)
      optimization_engine.py   edited copy: what the planner believes once it knows of the disruption
      world.py                 edited copy: what is really true with the disruption
      data/                    OPTIONAL full dataset copy, for disruptions that need new rows (for example
                               an emergency supplier). The real world and the informed planner use it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path

TWIN = Path(__file__).parent
BASE_ENGINE = TWIN / "optimization_engine.py"
BASE_WORLD = TWIN / "world.py"

# The functions each file must keep (same names and parameters as the base copies; bodies may change).
ENGINE_FUNCS = ("unit_price", "transport_cost", "lead_time", "demand_forecast", "holding_cost",
                "lost_sale_penalty", "offer_capacity", "supplier_capacity", "warehouse_capacity",
                "route_available", "extra_constraints", "solve_window")
WORLD_FUNCS = ("unit_price", "transport_cost", "lead_time", "demand_mean", "demand_sd", "holding_cost",
               "lost_sale_penalty", "offer_capacity", "supplier_capacity", "route_open", "initial_inventory",
               "confirm_orders", "extra_processes")

# Template fields. Only these are required: the shape of a disruption is free, its description is the
# record of what was confirmed with the user. Periods are numbered from 0.
TEMPLATE_REQUIRED = ("disruption_name", "description", "start_period", "end_period")

_cache: dict[str, object] = {}


def file_hash(path: str | Path) -> str:
    """sha256 of a file's content (recorded in sim_results.json as the model version)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path: str | Path):
    """Import a model file by path (cached by content)."""
    path = Path(path).resolve()
    h = file_hash(path)
    if h not in _cache:
        name = f"twin_model_{path.stem}_{h[:16]}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod          # needed by dataclasses/pickle inside the module
        spec.loader.exec_module(mod)
        _cache[h] = mod
    return _cache[h]


def signature_problems(path: str | Path, base: str | Path, required: tuple[str, ...]) -> list[str]:
    """Functions that are missing or whose parameters differ from the base copy."""
    mod, ref = load(path), load(base)
    out = []
    for f in required:
        if not callable(getattr(mod, f, None)):
            out.append(f"{Path(path).name}: function {f}() is missing")
        elif list(inspect.signature(getattr(mod, f)).parameters) != list(inspect.signature(getattr(ref, f)).parameters):
            out.append(f"{Path(path).name}: {f}() must keep the parameters "
                       f"({', '.join(inspect.signature(getattr(ref, f)).parameters)})")
    return out


@dataclass
class Scenario:
    folder: Path
    template: dict
    engine: Path          # edited optimization_engine.py
    world: Path           # edited world.py
    data: Path | None     # optional dataset copy

    @property
    def start(self) -> int:
        return int(self.template["start_period"])

    @property
    def known_from(self) -> int:
        """Period from which the recovery planner uses the edited model (default: the disruption start)."""
        kf = self.template.get("known_from_period")
        try:
            return int(self.template.get("start_period") if kf in (None, "") else kf)
        except (TypeError, ValueError):
            return 0          # only reached with an invalid template, which template_problems reports


def template_problems(t: dict, horizon: int) -> list[str]:
    """Everything wrong with a template (an empty list means it is usable)."""
    errs = [f"template is missing: {k}" for k in TEMPLATE_REQUIRED if t.get(k) in (None, "")]
    if errs:
        return errs
    try:
        a, b = int(t["start_period"]), int(t["end_period"])
        kf = a if t.get("known_from_period") in (None, "") else int(t["known_from_period"])
    except (TypeError, ValueError):
        return ["start_period, end_period and known_from_period must be whole numbers"]
    if not 0 <= a <= b < horizon:
        errs.append(f"window {a}-{b} is outside periods 0-{horizon - 1}")
    if not 0 <= kf < horizon:
        errs.append(f"known_from_period {kf} is outside periods 0-{horizon - 1}")
    return errs


def load_scenario(folder: str | Path) -> Scenario:
    """Read a scenario folder. Missing model files fall back to the base copies (nothing changed there)."""
    folder = Path(folder)
    t = json.loads((folder / "template.json").read_text())
    eng = folder / "optimization_engine.py"
    wld = folder / "world.py"
    data = folder / "data"
    return Scenario(folder, t, eng if eng.exists() else BASE_ENGINE, wld if wld.exists() else BASE_WORLD,
                    data if data.is_dir() else None)
