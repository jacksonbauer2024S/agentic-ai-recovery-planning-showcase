"""Deterministic fact sheet the interpreter is allowed to explain.

HOW TO READ THIS FILE
  build_facts(result, scenario_dir=None) reads a sim_results.json dict and returns a FactSheet:
    - every fact has a stable id (T1, N1, C1, S2, P1, K1, ...) and a plain-language sentence;
    - numeric facts also carry named metrics (cost_change=-7480, lost_units=206.0, ...);
    - the interpreter may cite only these ids, and a quantitative claim must name the metric it uses;
    - "which suppliers take over", remaining lost demand, cost change and time to normal are computed
      here, in code, not by the LLM (mitigation 2: the interpreter is read-only).

  The fact sheet is the interpreter's analogue of the skeptic's evidence packet: fresh, factual, and
  independent of any model reasoning. It also carries the known supplier/product/warehouse ids, the model
  changes, the model file hashes and (when a scenario folder is supplied) the base and modified model text.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import ROOT

FACT_VERSION = "2"
SCENARIOS = ("nominal", "do_nothing", "recovery")
LABELS = {
    "nominal": "Normal conditions",
    "do_nothing": "Disruption, no re-plan",
    "recovery": "Disruption, re-planned",
}
SUFFIX = {"nominal": "nominal", "do_nothing": "no_replan", "recovery": "replanned"}
PREFIX = {"nominal": "N", "do_nothing": "D", "recovery": "R"}

_NUMBER = re.compile(
    r"""(?<![A-Za-z0-9_])          # not inside an id such as PLANT02
        (?P<sign>-)?\s*\$?\s*
        (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
        \s*(?:(?P<suffix>[kKmMbB])(?![A-Za-z])|(?P<word>thousand|million|billion)\b)?
        \s*(?P<pct>%)?""",
    re.X | re.I,
)
_ENTITY = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*")
_CHANGE_LINE = re.compile(r"^[^\[]+\[([^\]]*)\]")
_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}
_WORD_SUFFIX = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_BRACKET = re.compile(r"\[([^\]]+)\]")


@dataclass(frozen=True)
class Metric:
    """A named value the interpreter may quote; keywords keep it attached to the right sentence."""
    name: str
    values: tuple[float, ...]
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class Fact:
    id: str
    category: str
    text: str
    values: tuple[float, ...] = ()
    metrics: tuple[Metric, ...] = ()


@dataclass
class FactSheet:
    dataset: str
    unit: str
    period_length_days: float
    template: dict
    facts: list[Fact]
    model_changes: dict
    model_version: dict
    known_ids: set[str]
    model_sources: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    version: str = FACT_VERSION

    def by_id(self) -> dict[str, Fact]:
        return {f.id: f for f in self.facts}

    def refs(self) -> set[str]:
        return {f.id for f in self.facts}

    def metric_names(self, ids: Iterable[str] | None = None) -> set[str]:
        by = self.by_id()
        out: set[str] = set()
        for fact_id in (self.refs() if ids is None else ids):
            fact = by.get(fact_id)
            if fact is not None:
                out.update(metric.name for metric in fact.metrics)
        return out

    def metrics_for(self, ids: Iterable[str], names: Iterable[str]) -> dict[str, list[Metric]]:
        wanted = set(names)
        by = self.by_id()
        out: dict[str, list[Metric]] = {}
        for fact_id in ids:
            fact = by.get(fact_id)
            if fact is None:
                continue
            for metric in fact.metrics:
                if metric.name in wanted:
                    out.setdefault(metric.name, []).append(metric)
        return out

    def metric_values(self, ids: Iterable[str], names: Iterable[str]) -> set[float]:
        out: set[float] = set()
        for metrics in self.metrics_for(ids, names).values():
            for metric in metrics:
                out.update(metric.values)
        return out

    def numbers_for(self, ids: Iterable[str]) -> set[float]:
        by = self.by_id()
        out: set[float] = set()
        for fact_id in ids:
            fact = by.get(fact_id)
            if fact is not None:
                out.update(fact.values)
                out.update(extract_numbers(fact.text))
                for metric in fact.metrics:
                    out.update(metric.values)
        return out

    def all_numbers(self) -> set[float]:
        return self.numbers_for(self.refs())

    def unknown_ids(self, text: str) -> list[str]:
        """Tokens that look like an existing id shape but are not in the dataset (PLANT99, S9)."""
        shapes = [_id_shape(fact_id) for fact_id in self.known_ids]
        out: set[str] = set()
        for token in entity_tokens(text):
            if token in self.known_ids:
                continue
            if any(shape.match(token) for shape in shapes):
                out.add(token)
        return sorted(out)

    def render(self, max_chars: int | None = None) -> str:
        text = "\n".join(f"[{f.id}{_metric_header(f)}] {f.text}" for f in self.facts)
        if max_chars and len(text) > max_chars:
            text = text[:max_chars].rsplit("\n", 1)[0] + "\n[facts truncated]"
        return text


def _metric(name: str, values: Iterable[float], *keywords: str) -> Metric:
    return Metric(name, tuple(float(v) for v in values), tuple(keywords))


def _fmt_metric(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _metric_header(fact: Fact) -> str:
    if not fact.metrics:
        return ""
    parts = []
    for metric in fact.metrics:
        rendered = (_fmt_metric(metric.values[0]) if len(metric.values) == 1
                    else "[" + ", ".join(_fmt_metric(v) for v in metric.values) + "]")
        parts.append(f"{metric.name}={rendered}")
    return " | " + ", ".join(parts)


def _id_shape(token: str) -> re.Pattern:
    parts = re.findall(r"\d+|\D+", token)
    pattern = "".join(r"\d+" if part.isdigit() else re.escape(part) for part in parts)
    return re.compile(rf"^{pattern}$")


def extract_numbers(text: str) -> list[float]:
    """Numbers in a sentence, including $, commas, k/m/b suffixes and percentages (value and fraction)."""
    out: list[float] = []
    for match in _NUMBER.finditer(text or ""):
        try:
            value = float(match.group("num").replace(",", ""))
        except ValueError:
            continue
        if match.group("sign") == "-":
            value = -value
        if match.group("word"):
            value *= _WORD_SUFFIX[match.group("word").lower()]
        elif match.group("suffix"):
            value *= _SUFFIX[match.group("suffix").lower()]
        out.append(value)
        if match.group("pct"):
            out.append(value / 100.0)
    return out


def entity_tokens(text: str) -> list[str]:
    """Identifier-looking tokens (S2, PLANT02, F01) that a sentence mentions."""
    return [t for t in _ENTITY.findall(text or "") if t[0].isupper()]


def metric_keyword_problem(text: str, metric: Metric) -> str | None:
    """The claim must mention the metric's topic and any entity embedded in its name (units_received[S1])."""
    lowered = (text or "").lower()
    if metric.keywords and not any(word in lowered for word in metric.keywords):
        return f"metric {metric.name} requires one of {', '.join(metric.keywords)} in the claim"
    for entity in _BRACKET.findall(metric.name):
        if entity not in (text or ""):
            return f"metric {metric.name} requires {entity} in the claim"
    return None


def numbers_supported(values: Iterable[float], allowed: Iterable[float]) -> tuple[bool, float | None]:
    """Whether every value is close to one in `allowed` (1% or 1 unit, to tolerate rounding)."""
    pool = list(allowed)
    for value in values:
        if not any(abs(value - candidate) <= max(1.0, 0.02 * abs(candidate)) for candidate in pool):
            return False, value
    return True, None


def _money(value: float) -> str:
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


def _signed_money(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.0f}"


def _num(value: float) -> str:
    return f"{value:,.1f}"


def _signed_num(value: float) -> str:
    return f"{value:+,.1f}"


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _signed_pct(value: float) -> str:
    return f"{value * 100:+.1f}"


def _present(*values: Any) -> bool:
    return all(v is not None for v in values)


def _changed_suppliers(result: dict) -> list[str]:
    changes = result.get("model_changes") or {}
    lines = (changes.get("world_parameters") or []) + (changes.get("planner_parameters") or [])
    template = result.get("disruption_template") or {}
    details = template.get("details") or {}
    out: list[str] = []
    if details.get("supplier_id"):
        out.append(str(details["supplier_id"]))
    for line in lines:
        match = _CHANGE_LINE.match(line)
        if match:
            supplier = match.group(1).split(",")[0].strip()
            if supplier and supplier not in out:
                out.append(supplier)
    return out


def _per_period(result: dict, scenario: str, field_name: str) -> list[float]:
    trace = ((result.get("scenarios") or {}).get(scenario) or {}).get("per_period_mean") or {}
    return [float(v) for v in (trace.get(field_name) or [])]


def _time_to_normal(result: dict, scenario: str, threshold: float) -> int | None:
    """Same definition as ui/results_views.recovery_kpis: 3 periods at or below the normal 95th percentile."""
    lost = _per_period(result, scenario, "lost")
    end = int((result.get("disruption_template") or {}).get("end_period", -1))
    start = end + 1
    if start >= len(lost):
        return 0
    sustain = min(3, len(lost) - start)
    for period in range(start, len(lost) - sustain + 1):
        if all(float(v) <= threshold for v in lost[period:period + sustain]):
            return period - end
    return None


def _scenario_facts(result: dict, facts: list[Fact]) -> None:
    for key in SCENARIOS:
        scenario = (result.get("scenarios") or {}).get(key) or {}
        if not scenario:
            continue
        prefix = PREFIX[key]
        label = LABELS[key]
        fill = scenario.get("fill_rate_mean")
        lost = scenario.get("lost_demand_units_mean")
        cost = scenario.get("overall_cost_mean")
        runs = scenario.get("runs")
        parts = [f"{label}:"]
        values: list[float] = []
        metrics: list[Metric] = []
        if fill is not None:
            parts.append(f"demand served {_pct(fill)};")
            values.append(float(fill))
            metrics.append(_metric("fill_rate", (fill, float(fill) * 100), "served", "fill", "demand", "%"))
        if lost is not None:
            parts.append(f"lost {_num(lost)} units;")
            values.append(float(lost))
            metrics.append(_metric("lost_units", (lost,), "lost"))
        if cost is not None:
            parts.append(f"total cost {_money(cost)};")
            values.append(float(cost))
            metrics.append(_metric("total_cost", (cost,), "cost"))
        if runs is not None:
            parts.append(f"{int(runs)} simulation runs.")
            values.append(float(runs))
            metrics.append(_metric("runs", (runs,), "run"))
        if len(parts) > 1:
            facts.append(Fact(f"{prefix}1", "headline", " ".join(parts), tuple(values), tuple(metrics)))

        breakdown = []
        values = []
        metrics = []
        for name, field_name, metric_name, keywords in (
                ("purchase cost", "purchase_cost_mean", "purchase_cost", ("purchase",)),
                ("holding cost", "holding_cost_mean", "holding_cost", ("holding",)),
                ("lost-sale penalty", "lost_demand_cost_mean", "lost_sale_penalty", ("penalty",))):
            value = scenario.get(field_name)
            if value is not None:
                breakdown.append(f"{name} {_money(value)}")
                values.append(float(value))
                metrics.append(_metric(metric_name, (value,), *keywords))
        for name, field_name, metric_name, keywords in (
                ("refused units", "refused_units_mean", "refused_units", ("refused",)),
                ("demand units", "demand_units_mean", "demand_units", ("demand",))):
            value = scenario.get(field_name)
            if value is not None:
                breakdown.append(f"{name} {_num(value)}")
                values.append(float(value))
                metrics.append(_metric(metric_name, (value,), *keywords))
        if breakdown:
            facts.append(Fact(f"{prefix}2", "headline", f"{label} breakdown: " + "; ".join(breakdown) + ".",
                              tuple(values), tuple(metrics)))

        cost_range = scenario.get("overall_cost_p5_p95")
        if isinstance(cost_range, (list, tuple)) and len(cost_range) == 2:
            facts.append(Fact(
                f"{prefix}3", "uncertainty",
                f"{label} total cost 5th-95th percentile range: {_money(cost_range[0])} to {_money(cost_range[1])}.",
                (float(cost_range[0]), float(cost_range[1])),
                (_metric("cost_p5", (cost_range[0],), "percentile", "range", "cost"),
                 _metric("cost_p95", (cost_range[1],), "percentile", "range", "cost"))))


def _comparison_facts(result: dict, facts: list[Fact]) -> None:
    scenarios = result.get("scenarios") or {}
    comparison = result.get("comparison") or {}
    avoided = comparison.get("lost_demand_units_avoided_vs_do_nothing")
    fill_change = comparison.get("fill_rate_change_vs_do_nothing")
    cost_change = comparison.get("overall_cost_change_vs_do_nothing")
    if any(v is not None for v in (avoided, fill_change, cost_change)):
        parts = ["Re-planning versus keeping the original plan:"]
        values: list[float] = []
        metrics: list[Metric] = []
        if avoided is not None:
            parts.append(f"{_num(avoided)} lost units avoided;")
            values.append(float(avoided))
            metrics.append(_metric("lost_units_avoided", (avoided,), "avoid"))
        if fill_change is not None:
            parts.append(f"demand served {_signed_pct(fill_change)} percentage points;")
            values.append(float(fill_change))
            metrics.append(_metric("fill_change_points", (float(fill_change) * 100, fill_change),
                                   "served", "fill", "demand"))
        if cost_change is not None:
            direction = "lower" if cost_change < 0 else "higher"
            parts.append(f"total cost {_signed_money(cost_change)} ({direction} by {_money(abs(cost_change))}).")
            values += [float(cost_change), abs(float(cost_change))]
            metrics.append(_metric("cost_change", (cost_change, abs(float(cost_change))), "cost", "saving"))
        facts.append(Fact("C1", "comparison", " ".join(parts), tuple(values), tuple(metrics)))

    nominal = scenarios.get("nominal") or {}
    recovery = scenarios.get("recovery") or {}
    do_nothing = scenarios.get("do_nothing") or {}
    for id_, current, baseline, label in (
            ("C2", recovery, nominal, "Re-planned versus normal conditions"),
            ("C3", do_nothing, nominal, "No re-plan versus normal conditions")):
        if not current or not baseline:
            continue
        parts, values, metrics = [f"{label}:"], [], []
        for name, field_name in (("demand served", "fill_rate_mean"),
                                 ("lost units", "lost_demand_units_mean"),
                                 ("total cost", "overall_cost_mean")):
            if not _present(current.get(field_name), baseline.get(field_name)):
                continue
            delta = float(current[field_name]) - float(baseline[field_name])
            values += [float(current[field_name]), float(baseline[field_name]), delta]
            if field_name == "fill_rate_mean":
                parts.append(f"{_signed_pct(delta)} percentage points;")
                metrics.append(_metric("fill_change_points", (delta * 100, delta), "served", "fill", "demand"))
            elif field_name == "lost_demand_units_mean":
                parts.append(f"{_signed_num(delta)} lost units;")
                metrics.append(_metric("lost_units_change", (delta, abs(delta)), "lost"))
            else:
                parts.append(f"{_signed_money(delta)} cost change;")
                metrics.append(_metric("cost_change", (delta, abs(delta)), "cost", "saving"))
        if values:
            facts.append(Fact(id_, "comparison", " ".join(parts).rstrip(";") + ".", tuple(values), tuple(metrics)))


def _supplier_facts(result: dict, facts: list[Fact]) -> None:
    scenarios = result.get("scenarios") or {}
    received = {k: ((scenarios.get(k) or {}).get("units_received_by_supplier") or {}) for k in SCENARIOS}
    recovery, do_nothing, nominal = received["recovery"], received["do_nothing"], received["nominal"]
    if recovery:
        ranked = sorted(recovery, key=lambda s: -float(recovery[s]))
        top = ranked[:6]
        facts.append(Fact(
            "S1", "supplier",
            "Largest suppliers by units received when re-planned: "
            + "; ".join(f"{s} {_num(float(recovery[s]))}" for s in top) + ".",
            tuple(float(recovery[s]) for s in top),
            tuple(_metric(f"units_received[{s}]", (recovery[s],), "unit", "supplied", "received") for s in top)))
    if recovery and do_nothing:
        deltas = {s: float(recovery.get(s, 0.0)) - float(do_nothing.get(s, 0.0))
                  for s in set(recovery) | set(do_nothing)}
        gains = sorted(((s, d) for s, d in deltas.items() if d > 0.5), key=lambda pair: -pair[1])
        if gains:
            facts.append(Fact(
                "S2", "supplier",
                "Suppliers that supplied more units when re-planned than with no re-plan: "
                + "; ".join(f"{s} {_signed_num(d)}" for s, d in gains[:8]) + ".",
                tuple(d for _, d in gains[:8]),
                tuple(_metric(f"units_change[{s}]", (d, abs(d)), "unit", "supplied")
                      for s, d in gains[:8])))
        losses = sorted(((s, d) for s, d in deltas.items() if d < -0.5), key=lambda pair: pair[1])
        if losses:
            facts.append(Fact(
                "S3", "supplier",
                "Suppliers that supplied fewer units when re-planned than with no re-plan: "
                + "; ".join(f"{s} {_signed_num(d)}" for s, d in losses[:8]) + ".",
                tuple(d for _, d in losses[:8]),
                tuple(_metric(f"units_change[{s}]", (d, abs(d)), "unit", "supplied")
                      for s, d in losses[:8])))
    changed = _changed_suppliers(result)
    rows, values, metrics = [], [], []
    for supplier in changed:
        pieces = []
        for label, table, suffix, keywords in (
                ("normal", nominal, "normal", ("normal",)),
                ("no re-plan", do_nothing, "no_replan", ("no re-plan", "no_replan")),
                ("re-planned", recovery, "replanned", ("planned", "replanned"))):
            if supplier in table:
                value = float(table[supplier])
                pieces.append(f"{label} {_num(value)}")
                values.append(value)
                metrics.append(_metric(f"units_received[{supplier}].{suffix}", (value,), *keywords))
        if pieces:
            rows.append(f"{supplier}: " + ", ".join(pieces))
    if rows:
        facts.append(Fact(
            "S4", "supplier",
            "Supplier(s) named in the model change and units received: " + "; ".join(rows) + ".",
            tuple(values), tuple(metrics)))


def _fill_facts(result: dict, facts: list[Fact]) -> None:
    scenarios = result.get("scenarios") or {}
    for id_, key, noun, name in (
            ("P1", "fill_rate_by_product", "Products", "product"),
            ("W1", "fill_rate_by_warehouse", "Customers / warehouses", "warehouse")):
        recovery = ((scenarios.get("recovery") or {}).get(key) or {})
        do_nothing = ((scenarios.get("do_nothing") or {}).get(key) or {})
        if not recovery:
            continue
        items = sorted(recovery, key=lambda item: float(recovery[item]))[:5]
        parts, values, metrics = [], [], []
        for item in items:
            value = float(recovery[item])
            pieces = [f"{item} {_pct(value)}"]
            values.append(value)
            metrics.append(_metric(f"fill_rate[{item}]", (value, value * 100), "served", "fill", "demand", "%"))
            if item in do_nothing:
                no_replan = float(do_nothing[item])
                pieces.append(f"(no re-plan {_pct(no_replan)})")
                values.append(no_replan)
                metrics.append(_metric(f"fill_rate_no_replan[{item}]", (no_replan, no_replan * 100),
                                       "served", "fill", "demand", "%"))
            parts.append(" ".join(pieces))
        facts.append(Fact(
            id_, name,
            f"{noun} with the lowest demand served when re-planned: " + "; ".join(parts) + ".",
            tuple(values), tuple(metrics)))


def _recovery_facts(result: dict, facts: list[Fact], unit: str) -> None:
    end = (result.get("disruption_template") or {}).get("end_period")
    nominal_lost = _per_period(result, "nominal", "lost")
    threshold = max(float(np.percentile(nominal_lost, 95)) if nominal_lost else 0.0, 1e-9)
    if end is not None:
        times = {k: (0 if k == "nominal" else _time_to_normal(result, k, threshold)) for k in SCENARIOS}
        pieces, values = [], [threshold, float(end)]
        metrics = [_metric("baseline_lost_units", (threshold,), "baseline", "lost")]
        for key in SCENARIOS:
            value = times[key]
            pieces.append(f"{LABELS[key].lower()} " + ("not within the horizon" if value is None else f"{value}"))
            if value is not None:
                values.append(float(value))
                keywords = ("normal",) if key == "nominal" else (
                    ("no re-plan", "no_replan", "normal") if key == "do_nothing" else ("planned", "normal"))
                metrics.append(_metric(f"time_to_normal_{SUFFIX[key]}", (value,), *keywords))
        facts.append(Fact(
            "K1", "recovery",
            f"Periods after the disruption until lost units return to the normal baseline and stay there "
            f"(baseline {_num(threshold)} lost units per {unit}): "
            + "; ".join(pieces) + ".", tuple(values), tuple(metrics)))

    after_parts, after_values, after_metrics = [], [], []
    during_parts, during_values, during_metrics = [], [], []
    peak_parts, peak_values, peak_metrics = [], [], []
    for key in SCENARIOS:
        lost = _per_period(result, key, "lost")
        if not lost:
            continue
        if end is not None:
            after = float(np.sum(lost[int(end) + 1:]))
            after_parts.append(f"{LABELS[key].lower()} {_num(after)}")
            after_values.append(after)
            after_metrics.append(_metric(f"lost_units_after_{SUFFIX[key]}", (after,), "after", "lost"))
            during = float(np.sum(lost[:int(end) + 1]))
            during_parts.append(f"{LABELS[key].lower()} {_num(during)}")
            during_values.append(during)
            during_metrics.append(_metric(f"lost_units_during_{SUFFIX[key]}", (during,), "during", "lost"))
        peak = float(np.max(lost))
        peak_parts.append(f"{LABELS[key].lower()} {_num(peak)}")
        peak_values.append(peak)
        peak_metrics.append(_metric(f"peak_lost_units_{SUFFIX[key]}", (peak,), "peak", "lost"))
    if after_parts:
        facts.append(Fact("K2", "recovery", "Lost units after the disruption window: "
                          + "; ".join(after_parts) + ".", tuple(after_values), tuple(after_metrics)))
        facts.append(Fact("K3", "recovery", "Lost units during the disruption window: "
                          + "; ".join(during_parts) + ".", tuple(during_values), tuple(during_metrics)))
    if peak_parts:
        facts.append(Fact("K4", "recovery", "Peak lost units in one period: "
                          + "; ".join(peak_parts) + ".", tuple(peak_values), tuple(peak_metrics)))


def _uncertainty_facts(result: dict, facts: list[Fact]) -> None:
    scenarios = result.get("scenarios") or {}
    a = (scenarios.get("do_nothing") or {}).get("overall_cost_p5_p95")
    b = (scenarios.get("recovery") or {}).get("overall_cost_p5_p95")
    if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == 2 and len(b) == 2):
        return
    overlap = not (a[1] < b[0] or b[1] < a[0])
    facts.append(Fact(
        "U1", "uncertainty",
        ("The 5th-95th percentile cost ranges of no re-plan and re-planned overlap, so the cost difference "
         "is within run-to-run noise.") if overlap else
        ("The 5th-95th percentile cost ranges of no re-plan and re-planned do not overlap, so the cost "
         "difference is larger than run-to-run noise."),
        (float(a[0]), float(a[1]), float(b[0]), float(b[1])),
        (_metric("cost_range_no_replan", (a[0], a[1]), "range", "cost", "percentile"),
         _metric("cost_range_replanned", (b[0], b[1]), "range", "cost", "percentile"))))


def _model_facts(result: dict, facts: list[Fact]) -> None:
    changes = result.get("model_changes") or {}
    lines = []
    for side, label in (("planner_parameters", "planner"), ("world_parameters", "world"),
                        ("belief_vs_truth", "belief vs truth")):
        for line in (changes.get(side) or [])[:12]:
            lines.append(f"{label}: {line}")
    changed_functions = changes.get("changed_functions") or {}
    for file, names in changed_functions.items():
        if names:
            lines.append(f"changed functions in {file}: {', '.join(names)}")
    if lines:
        text = "Model changes: " + " | ".join(lines)
        facts.append(Fact("H1", "model", text, tuple(extract_numbers(text))))

    versions = result.get("model_version") or {}
    if versions:
        parts = [f"{name} {str(value)[:12]}" for name, value in versions.items() if value]
        if parts:
            facts.append(Fact("V1", "model", "Model file versions (sha256, first 12 characters): "
                              + "; ".join(parts) + "."))


def _model_sources(scenario_dir: str | Path | None, notes: list[str],
                   limit: int = 60000) -> dict[str, str]:
    if scenario_dir is None:
        notes.append("The modified model source was not supplied; the interpreter sees the model changes and hashes.")
        return {}
    folder = Path(scenario_dir)
    candidates = {
        "BASE_ENGINE": ROOT / "twin" / "optimization_engine.py",
        "SCENARIO_ENGINE": folder / "optimization_engine.py",
        "BASE_WORLD": ROOT / "twin" / "world.py",
        "SCENARIO_WORLD": folder / "world.py",
    }
    out: dict[str, str] = {}
    for name, path in candidates.items():
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError:
            continue
        out[name] = text
    total = sum(len(v) for v in out.values())
    if total > limit:
        scale = limit / total
        out = {k: v[:max(1000, int(len(v) * scale))] for k, v in out.items()}
        notes.append("The model source was shortened to fit the interpreter context.")
    return out


def _mentions_window(description: str, start: Any, end: Any) -> bool:
    if start is None or end is None:
        return False
    text = str(description or "")
    return (re.search(rf"(?<!\d){re.escape(str(start))}(?!\d)", text) is not None
            and re.search(rf"(?<!\d){re.escape(str(end))}(?!\d)", text) is not None)


def build_facts(result: dict, scenario_dir: str | Path | None = None) -> FactSheet:
    """Build the full evidence sheet for one sim_results.json dict."""
    if not isinstance(result, dict):
        raise TypeError("build_facts expects the dict loaded from sim_results.json")
    template = result.get("disruption_template") or {}
    size = result.get("size") or {}
    raw_days = size.get("period_length_days") or 1
    try:
        days = float(raw_days)
    except (TypeError, ValueError):
        days = 1.0
    unit = {1.0: "day", 7.0: "week"}.get(days, f"{days:g}-day period")

    facts: list[Fact] = []
    name = result.get("disruption_name") or template.get("disruption_name") or "the disruption"
    start, end = template.get("start_period"), template.get("end_period")
    known_from = template.get("known_from_period")
    details = template.get("details") or {}
    description = str(template.get("description") or "")

    parts = [f'Disruption "{name}".']
    if description:
        parts.append(description)
    if start is not None and end is not None and not _mentions_window(description, start, end):
        parts.append(f"Affected window: periods {start}-{end} "
                     f"({unit}s {int(start) + 1}-{int(end) + 1} counting from 1).")
    if known_from is not None:
        parts.append(f"The planner learns of it from period {known_from}.")
    for key, label in (("supplier_id", "Affected supplier"), ("product_id", "Affected product"),
                       ("warehouse_id", "Affected customer / warehouse")):
        if details.get(key):
            parts.append(f"{label}: {details[key]}.")
    impact = details.get("impact_pct")
    try:
        impact_value = None if impact is None else float(impact)
    except (TypeError, ValueError):
        impact_value = None
    if impact_value is not None:
        parts.append(f"Impact: {impact_value:g}% lost.")
    t_values = [v for v in (start, end, known_from, impact_value) if isinstance(v, (int, float))]
    t_metrics: list[Metric] = []
    if start is not None:
        t_metrics.append(_metric("start_period", (start,), "period"))
    if end is not None:
        t_metrics.append(_metric("end_period", (end,), "period"))
    if known_from is not None:
        t_metrics.append(_metric("known_from_period", (known_from,), "period"))
    if impact_value is not None:
        t_metrics.append(_metric("impact_pct", (impact_value,), "lost", "impact"))
    facts.append(Fact("T1", "disruption", " ".join(parts), tuple(float(v) for v in t_values),
                      tuple(t_metrics)))

    _scenario_facts(result, facts)
    _comparison_facts(result, facts)
    _supplier_facts(result, facts)
    _fill_facts(result, facts)
    _recovery_facts(result, facts, unit)
    _uncertainty_facts(result, facts)
    _model_facts(result, facts)

    notes: list[str] = []
    sources = _model_sources(scenario_dir, notes)

    known: set[str] = set()
    for key in SCENARIOS:
        scenario = (result.get("scenarios") or {}).get(key) or {}
        for field_name in ("units_received_by_supplier", "fill_rate_by_product", "fill_rate_by_warehouse"):
            known.update((scenario.get(field_name) or {}).keys())
    for key in ("supplier_id", "product_id", "warehouse_id"):
        if details.get(key):
            known.add(str(details[key]))
    known.update(_changed_suppliers(result))
    for line in ((result.get("model_changes") or {}).get("world_parameters") or []) + \
                ((result.get("model_changes") or {}).get("planner_parameters") or []):
        known.update(entity_tokens(line))
    known = {str(i) for i in known if i}

    return FactSheet(
        dataset=str(result.get("dataset") or ""),
        unit=unit,
        period_length_days=days,
        template=template,
        facts=facts,
        model_changes=result.get("model_changes") or {},
        model_version=result.get("model_version") or {},
        known_ids=known,
        model_sources=sources,
        notes=notes,
    )


def load_run(run: str | Path | dict) -> dict:
    if isinstance(run, dict):
        return run
    return json.loads(Path(run).read_text(encoding="utf-8"))
