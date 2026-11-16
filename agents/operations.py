"""The modeler's constrained action space: the only way an LLM edit reaches a model file (mitigations 1, 2, 10).

HOW TO READ THIS FILE
  EDITABLE                 which functions of which file may be replaced (AGENT_GUIDE.md "What to edit");
                           solve_window and everything in twin/simulation.py are mechanics and are refused
  guard_edit(edit, ...)    deterministic checks of ONE proposed function before it is written:
                             - exactly one top-level `def` with the expected name and the base parameters
                             - no imports, file/OS access, eval/exec, or writes to `net` (the shared dataset)
                             - every ID-like string literal exists in the dataset (or in the new data rows):
                               "S9" or "PLANT99" that the data does not have is a hallucination and is refused
                             - a `# DISRUPTION EDIT` comment saying which template line it implements
  guard_rows(rows, ...)    new data rows: only new suppliers / offers / lanes, complete and well-typed
  build_draft(...)         writes a scenario folder (template + base copies with the accepted functions
                           replaced + optional data/ copy); returns the guard errors that blocked anything
  relaxation_findings(rep) after the twin's check: capacity raised, limit removed, price or lead time cut on
                           an existing entity -> the model was made easier, which the template must justify
  scope_findings(rep, t)   changes to IDs the template never mentions
  unified_diff(folder)     the edit as a diff against the base copies (what the skeptic reads)
"""
from __future__ import annotations

import ast
import csv
import difflib
import json
import re
import shutil
from pathlib import Path

from twin import models

from .schemas import DataRow, FunctionEdit

ENGINE_EDITABLE = ("unit_price", "transport_cost", "lead_time", "demand_forecast", "holding_cost",
                   "lost_sale_penalty", "offer_capacity", "supplier_capacity", "warehouse_capacity",
                   "route_available", "extra_constraints")
WORLD_EDITABLE = ("unit_price", "transport_cost", "lead_time", "demand_mean", "demand_sd", "holding_cost",
                  "lost_sale_penalty", "offer_capacity", "supplier_capacity", "route_open", "initial_inventory",
                  "confirm_orders", "extra_processes")
EDITABLE = {"optimization_engine.py": ENGINE_EDITABLE, "world.py": WORLD_EDITABLE}
BASE = {"optimization_engine.py": models.BASE_ENGINE, "world.py": models.BASE_WORLD}

FORBIDDEN_CALLS = {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "setattr",
                   "delattr", "input", "breakpoint", "exit", "quit"}
FORBIDDEN_NAMES = {"os", "sys", "subprocess", "shutil", "pathlib", "importlib", "builtins", "socket"}
ID_LIKE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*$")     # letters + digits: S2, PL1901, PLANT02, W1
SPLIT = re.compile(r"[:>|,]")                                            # "W1:P1", "S2:P1>W1" (simulation keys)

ROW_COLUMNS = {
    "suppliers.csv": ["supplier_id", "name", "country", "region", "total_capacity_per_period"],
    "supplier_products.csv": ["supplier_id", "product_id", "unit_price", "capacity_per_period"],
    "lanes.csv": ["supplier_id", "warehouse_id", "lead_time_periods", "transport_cost_per_unit", "source"],
}


def base_function_source(file: str, name: str) -> str:
    src = BASE[file].read_text()
    node = _find(ast.parse(src), name)
    return ast.get_source_segment(src, node) if node else ""


def _find(tree: ast.Module, name: str):
    return next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)


def _params(fn: ast.FunctionDef) -> list[str]:
    return [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]


def _id_literals(tree: ast.AST) -> set[str]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for part in SPLIT.split(node.value):
                part = part.strip()
                if ID_LIKE.match(part) and part[0].isupper():
                    out.add(part)
    return out


def guard_edit(edit: FunctionEdit, known_ids: set[str]) -> list[str]:
    """Problems with one proposed function (empty list = accepted)."""
    errs: list[str] = []
    where = f"{edit.file}:{edit.function}()"
    if edit.function not in EDITABLE[edit.file]:
        return [f"{where} may not be edited for a disruption (editable: {', '.join(EDITABLE[edit.file])}); "
                f"if the disruption cannot be expressed otherwise, set cannot_express"]
    code = edit.code.strip("\n")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"{where} does not parse: {e.msg} (line {e.lineno})"]
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    others = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
    if len(defs) != 1 or others:
        return [f"{where}: the code must be exactly one top-level `def {edit.function}(...)` (helpers go inside it)"]
    fn = defs[0]
    if fn.name != edit.function:
        errs.append(f"{where}: the def is named {fn.name}, expected {edit.function}")
    base_fn = _find(ast.parse(BASE[edit.file].read_text()), edit.function)
    if base_fn and _params(fn) != _params(base_fn):
        errs.append(f"{where}: parameters must stay ({', '.join(_params(base_fn))}), got ({', '.join(_params(fn))})")
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errs.append(f"{where}: imports are not allowed inside model functions")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            errs.append(f"{where}: {node.func.id}() is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errs.append(f"{where}: {node.id} is not available to model functions")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for tgt in targets:
                root = tgt
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                if isinstance(root, ast.Name) and root.id == "net" and tgt is not root:
                    errs.append(f"{where}: must not modify `net` (the dataset is shared); return the new value instead")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                "update", "pop", "clear", "setdefault", "__setitem__") and _rooted_at(node.func.value, "net"):
            errs.append(f"{where}: must not modify `net` (the dataset is shared)")
    unknown = sorted(i for i in _id_literals(fn) if i not in known_ids)
    if unknown:
        errs.append(f"{where}: unknown ID(s) {', '.join(unknown)}: use only IDs that exist in the dataset "
                    f"(or in data_rows); never invent one")
    if "DISRUPTION EDIT" not in code:
        errs.append(f"{where}: mark the change with a `# DISRUPTION EDIT: ...` comment restating the template line")
    return errs


def _rooted_at(node, name: str) -> bool:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return isinstance(node, ast.Name) and node.id == name


def guard_rows(rows: list[DataRow], dataset: Path) -> tuple[list[str], set[str]]:
    """Problems with proposed new rows, and the new IDs they introduce."""
    errs, new_ids = [], set()
    existing = {t: {tuple(r[c] for c in cols[:2]) for r in csv.DictReader(open(dataset / t, newline=""))}
                for t, cols in ROW_COLUMNS.items()}
    for i, dr in enumerate(rows):
        cols = ROW_COLUMNS[dr.table]
        missing = [c for c in cols if c not in dr.row and c not in ("source", "name", "country", "region",
                                                                     "total_capacity_per_period", "capacity_per_period")]
        extra = [c for c in dr.row if c not in cols]
        if missing or extra:
            errs.append(f"data_rows[{i}] {dr.table}: missing {missing} / unknown columns {extra} (columns: {cols})")
            continue
        key = tuple(str(dr.row.get(c, "")) for c in cols[:2])
        if key in existing[dr.table]:
            errs.append(f"data_rows[{i}] {dr.table}: {key} already exists; data rows may only ADD, never change rows")
        for c in ("unit_price", "transport_cost_per_unit", "capacity_per_period", "total_capacity_per_period"):
            v = dr.row.get(c)
            if v not in (None, ""):
                try:
                    if float(v) < 0:
                        errs.append(f"data_rows[{i}] {dr.table}.{c} is negative")
                except (TypeError, ValueError):
                    errs.append(f"data_rows[{i}] {dr.table}.{c} must be a number")
        if dr.table == "lanes.csv":
            try:
                if int(dr.row["lead_time_periods"]) < 1:
                    errs.append(f"data_rows[{i}] lanes.csv lead_time_periods must be >= 1")
            except (TypeError, ValueError):
                errs.append(f"data_rows[{i}] lanes.csv lead_time_periods must be a whole number")
        if dr.table == "suppliers.csv":
            new_ids.add(str(dr.row["supplier_id"]))
    return errs, new_ids


def _replace_function(src: str, name: str, new_code: str) -> str:
    node = _find(ast.parse(src), name)
    lines = src.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1]) + new_code.strip("\n") + "\n" + "".join(lines[node.end_lineno:])


def build_draft(folder: Path, dataset: Path, template: dict, edits: list[FunctionEdit],
                rows: list[DataRow], known_ids: set[str]) -> list[str]:
    """Write the scenario folder from scratch. Returns guard errors; nothing is written for a rejected edit."""
    row_errs, new_ids = guard_rows(rows, dataset)
    ids = known_ids | new_ids
    errs = list(row_errs)
    seen = set()
    for e in edits:
        if (e.file, e.function) in seen:
            errs.append(f"{e.file}:{e.function}() is edited twice; send one complete version")
        seen.add((e.file, e.function))
        errs += guard_edit(e, ids)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "template.json").write_text(json.dumps(template, indent=2) + "\n")
    for file, base in BASE.items():
        src = base.read_text()
        for e in edits:
            if e.file == file and not guard_edit(e, ids):
                src = _replace_function(src, e.function, e.code)
        (folder / file).write_text(src)
    if rows and not row_errs:
        shutil.copytree(dataset, folder / "data", ignore=shutil.ignore_patterns("ASSUMPTIONS.md", "disruptions"))
        for dr in rows:
            path = folder / "data" / dr.table
            text = path.read_text()
            with open(path, "a", newline="") as fh:
                if text and not text.endswith("\n"):
                    fh.write("\n")
                csv.writer(fh, lineterminator="\n").writerow(
                    ["" if dr.row.get(c) is None else dr.row.get(c, "") for c in ROW_COLUMNS[dr.table]])
    return errs


_LINE = re.compile(r"^(?P<f>\w+)\[(?P<key>[^\]]*)\] periods (?P<per>.+?): (?P<a>.+) -> (?P<b>.+)$")
LIMITS = ("offer_capacity", "supplier_capacity", "warehouse_capacity")
COSTS = ("unit_price", "transport_cost", "lead_time")


def _num(v: str):
    try:
        return float(v)
    except ValueError:
        return None


def relaxation_findings(report: dict, template: dict) -> list[str]:
    """Edits that make the model easier than the base: never allowed unless the user approved them."""
    allowed = set((template.get("details") or {}).get("approved_relaxations") or [])
    out = []
    ch = report.get("changes") or {}
    for side in ("planner_parameters", "world_parameters"):
        for line in ch.get(side, []):
            m = _LINE.match(line)
            if not m or m["a"] == "absent":
                continue                                     # new rows (emergency supplier) are not relaxations
            f, a, b = m["f"], m["a"], m["b"]
            na, nb = _num(a), _num(b)
            relaxed = ((f in LIMITS and ((na is not None and b == "None") or (na is not None and nb is not None and nb > na)))
                       or (f in COSTS and na is not None and nb is not None and nb < na))
            if relaxed and f not in allowed:
                out.append(f"RELAXATION ({side}): {line}")
    return out


def scope_findings(report: dict, template: dict, known_ids: set[str]) -> list[str]:
    """Changed parameters on IDs that the template never mentions (for the skeptic to judge)."""
    text = json.dumps(template)
    mentioned = {i for i in known_ids if re.search(rf"(?<![A-Za-z0-9]){re.escape(i)}(?![A-Za-z0-9])", text)}
    if not mentioned:
        return []
    out = []
    ch = report.get("changes") or {}
    for side in ("planner_parameters", "world_parameters"):
        for line in ch.get(side, []):
            m = _LINE.match(line)
            if m and m["a"] != "absent":
                keys = set(m["key"].split(","))
                if not keys & mentioned:
                    out.append(f"OUT OF SCOPE ({side}): {line} (template mentions {', '.join(sorted(mentioned))})")
    return out[:50]


def unified_diff(folder: Path) -> str:
    parts = []
    for file, base in BASE.items():
        new = folder / file
        if new.exists():
            parts += difflib.unified_diff(base.read_text().splitlines(keepends=True),
                                          new.read_text().splitlines(keepends=True),
                                          fromfile=f"base/{file}", tofile=f"scenario/{file}", n=2)
    if (folder / "data").is_dir():
        parts.append("\n(data/ copy with new rows: see the check report's 'absent -> value' lines)\n")
    return "".join(parts)
