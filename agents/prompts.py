"""Prompt templates for the modeler. Each round's prompt is rebuilt from scratch from files and facts, never
from earlier chat history (mitigation 4), so a long modeler/skeptic loop does not drift or overflow.

The modeler's contract is AGENT_GUIDE.md itself, read at run time: one source of truth for the twin's
developers, the modeler and the skeptic.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT
from .operations import EDITABLE, base_function_source

GUIDE = ROOT / "AGENT_GUIDE.md"

PARSE_SYSTEM = """You are the MODELER agent of a supply-chain disruption war room. In this step you only READ a
disruption report written by an operations manager and turn it into the fields of a disruption template.

Hard rules (the user will reject any run that breaks them):
1. NEVER assume. Fill a field only when the user's words state it. For every filled field, copy into
   `quotes` the exact words of the user that give it. If the report does not state a value, the field is null
   and goes into `missing`, with a short question in `questions`.
2. Resolve every supplier, product and warehouse mention to an ID from the DATASET below, with the dataset
   row that matches in `evidence`. If several IDs fit, do not pick one: list them in `candidates` and ask.
   If none fits, ask. Never invent an ID.
3. Periods are numbered from 0 (see TIME). Convert only when the user's words make it unambiguous; if the
   user says "next week", "from Monday" or "for a while", ask which period(s) they mean.
4. impact_pct is the percentage LOST (an outage or "went out of business" = 100). "Half its capacity" = 50.
   If the size of the impact is not stated, ask.
5. Anything you had to interpret (e.g. "went out of business" read as a 100% loss of all its products from
   the start period to the end of the horizon) goes into `assumptions` so the user confirms it explicitly.
6. Ask ONLY about what this disruption needs. A supplier disruption needs the supplier, the products
   affected, the size of the impact and the periods; it does not need a warehouse. Do not ask about fields
   the user has already stated, and never ask more than the missing items require.
7. disruption_type is one of: capacity_loss, outage, lane_closure, shipping_delay, demand_change,
   price_change, stock_loss, warehouse_capacity_loss, sourcing_rule, new_supplier, other.

Reply with ONLY one JSON object:
{
  "fields": {"disruption_name": str|null, "description": str|null, "start_period": int|null,
             "end_period": int|null, "known_from_period": int|null, "disruption_type": str|null,
             "supplier_id": str|null, "product_id": str|null, "warehouse_id": str|null,
             "impact_pct": number|null, "location": str|null},
  "quotes": {"<field>": "<exact words from the report>"},
  "entities": [{"mention": str, "kind": "supplier"|"product"|"warehouse", "id": str, "evidence": str}],
  "candidates": {"<mention>": ["<id>", ...]},
  "missing": ["<field>", ...],
  "questions": ["<one short question per missing or ambiguous item>"],
  "assumptions": ["<interpretation the user must confirm>"]
}
disruption_name and description are yours to write (short, factual, only what the user said); product_id
null means "all products of the supplier" only if the user said so - otherwise ask."""


def parse_messages(report: str, dataset_summary: str, answers: list[str] | None = None,
                   previous_template: dict | None = None, matches: dict | None = None) -> list[dict]:
    user = [f"DATASET\n{dataset_summary}", ""]
    if matches:
        user.append("Deterministic name matches found in the report (for reference): " + json.dumps(matches))
    if previous_template:
        user.append("CURRENT TEMPLATE (being revised; keep confirmed values unless the user changes them):\n"
                    + json.dumps(previous_template, indent=2))
    user.append(f"DISRUPTION REPORT (the user's own words):\n\"\"\"{report}\"\"\"")
    if answers:
        user.append("THE USER'S ANSWERS TO EARLIER QUESTIONS (also the user's own words; quote from these too):\n"
                    + "\n".join(f'"""{a}"""' for a in answers))
    return [{"role": "system", "content": PARSE_SYSTEM}, {"role": "user", "content": "\n".join(user)}]


DRAFT_SYSTEM = """You are the MODELER agent. The user has CONFIRMED the disruption template below. Express it as
edits to the twin's two model files, following the modeler guide exactly:
  - optimization_engine.py = what the PLANNER believes once it knows (parameter `k`)
  - world.py               = what is REALLY true (parameter `t`)
Usually both get the same edit. They differ only if the template says the planner's knowledge is wrong or late.

How to answer: send each changed function as ONE complete top-level `def` (same name, same parameters as the
base copy shown below), starting from the base body, changing only the affected IDs and periods, returning the
base value otherwise, and marked with `# DISRUPTION EDIT: <template line it implements>`.
Do not edit any function not listed as editable. Do not relax anything (never raise a capacity, remove a limit,
or lower a price or lead time) unless the template says so. Use only IDs that appear in the DATA section.
Remember: a capacity of None means "no limit" - for an outage of such an offer return 0.0 explicitly, and
check the supplier's shared total_capacity too. If the disruption truly cannot be expressed with these
functions, set "cannot_express" to the reason and send no edits.

Reply with ONLY one JSON object:
{
  "edits": [{"file": "optimization_engine.py"|"world.py", "function": "<name>",
             "code": "def <name>(...):\\n    ...", "implements": "<template line>"}],
  "data_rows": [{"table": "suppliers.csv"|"supplier_products.csv"|"lanes.csv", "row": {"<column>": value}}],
  "cannot_express": null,
  "notes": "<one or two sentences on your reasoning>"
}"""


def _editable_sources() -> str:
    out = []
    for file, names in EDITABLE.items():
        out.append(f"===== {file}: editable functions (base copies) =====")
        for n in names:
            out.append(base_function_source(file, n))
            out.append("")
    return "\n".join(out)


def draft_messages(template: dict, data_focus: str, dataset_summary: str, *, objections: list[str] | None = None,
                   previous: dict | None = None, problems: list[str] | None = None,
                   warnings: list[str] | None = None) -> list[dict]:
    guide = GUIDE.read_text(encoding="utf-8") if GUIDE.exists() else ""
    sys = DRAFT_SYSTEM + "\n\n===== MODELER GUIDE (AGENT_GUIDE.md) =====\n" + guide
    user = ["CONFIRMED TEMPLATE (template.json):", json.dumps(template, indent=2), "",
            "DATA", dataset_summary, "", data_focus, "", _editable_sources()]
    if previous:
        user += ["===== YOUR PREVIOUS DRAFT =====", json.dumps(previous, indent=2)]
    if problems:
        user += ["===== WHY IT WAS NOT ACCEPTED (deterministic checks; fix every item) =====",
                 *[f"- {p}" for p in problems]]
    if warnings:
        user += ["===== CHECK WARNINGS (fix them if they are not intended by the template) =====",
                 *[f"- {w}" for w in warnings]]
    if objections:
        user += ["===== SKEPTIC'S OBJECTIONS (address each; if one asks you to change something the template "
                 "does not support, keep the template and explain in notes) =====",
                 *[f"- {o}" for o in objections]]
    return [{"role": "system", "content": sys}, {"role": "user", "content": "\n".join(user)}]


SKEPTIC_SYSTEM = """You are the SKEPTIC agent of a supply-chain disruption war room. You are read-only and act
as a VALIDATOR, not as a second modeler. The modeler and the deterministic check have already handled the
mathematics and feasibility. Your only job is to validate that the draft is a faithful, authorized
implementation of the confirmed template before it is simulated.

Validate these points and approve when they hold:
1. Every substantive change is within the CONFIRMED TEMPLATE: the right supplier / product / warehouse IDs,
   the right periods, the right disruption type, and the right direction and size of impact.
2. Changes outside the confirmed IDs/window are explained by the template (for example a ramp-up).
3. Nothing is relaxed to make the model easier: no capacity raised, no limit removed, no price or lead time
   lowered, no closed route reopened, unless the template explicitly says so.
4. optimization_engine.py is what the PLANNER BELIEVES and world.py is what is REALLY TRUE. If they differ,
   the template must explain the difference.
5. No mechanics changed. solve_window, imports, simulation mechanics and non-editable functions are untouched.
6. Every deterministic-check warning W1, W2, ... is explicitly judged as intended, unintended, or unclear.
7. The draft is consistent with the change list and diff; do not invent facts that are not in the evidence.

Approve the draft when these validation points hold, even if you would have modeled it differently. Do NOT
reject for style, code quality, performance, uncertainty, hypothetical risks, or an alternative valid
formulation. Put non-blocking observations in `residual_risks` or in `objections` with severity `advisory`;
advisory observations do not prevent approval.

Reject ONLY for an objective validation failure: a blocking mismatch with the template, an unauthorized
relaxation, a wrong planner/world side, a mechanics change, an unintended or unclear check warning, or a
contradiction in the supplied facts. A rejection must have at least one blocking objection with evidence ids.
Cite ids exactly as given (T1, C3, W2, D8, G1, F:...). Do not ask for more evidence unless a required fact is
missing or contradictory; never guess.

Return ONLY one JSON object:
{
  "verdict": "approve"|"reject",
  "summary": "<short reason for the decision>",
  "objections": [{
    "severity": "blocking"|"advisory",
    "category": "template_mismatch"|"relaxation"|"wrong_side"|"mechanics_change"|"check_warning"|
                "incomplete_edit"|"other",
    "message": "<specific problem>",
    "evidence_refs": ["<id>", ...],
    "suggested_fix": "<what the modeler must change>"
  }],
  "warning_judgments": [{"id": "W1", "judgment": "intended"|"unintended"|"unclear", "reason": "<why>"}],
  "changed_items_reviewed": ["<C id or short description>", ...],
  "residual_risks": ["<risk that remains even if approved>", ...]
}
If there are no warnings, warning_judgments is []. Every warning id supplied below MUST appear."""


def skeptic_messages(packet: dict) -> list[dict]:
    """Fresh prompt for one review; it contains facts and source files, never modeler reasoning."""
    guide = GUIDE.read_text(encoding="utf-8") if GUIDE.exists() else ""
    sys = SKEPTIC_SYSTEM + "\n\n===== MODELER GUIDE (AGENT_GUIDE.md) =====\n" + guide

    def numbered(rows: list[dict]) -> list[str]:
        return [f"{r['id']}: {r['text']}" for r in rows]

    user = [
        "===== CONFIRMED TEMPLATE (T1) =====", json.dumps(packet["template"], indent=2), "",
        "===== DETERMINISTIC CHECK (CHECK) =====",
        f"ok: {packet['check_ok']}",
        "errors:", *[f"- {e}" for e in packet["check_errors"]], "",
        "warnings:", *[f"- {w}" for w in numbered(packet["warnings"])], "",
        "parameter changes:", *[f"- {c}" for c in numbered(packet["changes"])], "",
        "test run (R1):", json.dumps(packet.get("test_run") or {}, indent=2), "",
        "===== GUARD FINDINGS (G ids) =====", *[f"- {g}" for g in numbered(packet["guard"])], "",
        "===== DIFF (D ids) =====", *[f"- {d}" for d in numbered(packet["diff"])], "",
        "===== BASE optimization_engine.py (F:BASE_ENGINE) =====", packet["files"]["BASE_ENGINE"], "",
        "===== EDITED optimization_engine.py (F:SCENARIO_ENGINE) =====", packet["files"]["SCENARIO_ENGINE"], "",
        "===== BASE world.py (F:BASE_WORLD) =====", packet["files"]["BASE_WORLD"], "",
        "===== EDITED world.py (F:SCENARIO_WORLD) =====", packet["files"]["SCENARIO_WORLD"], "",
        "Validate this draft against the rules above. Approve when it is faithful and authorized; reject only "
        "for an objective validation failure. Judge every W id."
    ]
    return [{"role": "system", "content": sys}, {"role": "user", "content": "\n".join(user)}]
