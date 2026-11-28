"""Tests for the modeler agent, offline: the LLM is replaced by scripted replies (agents.llm.FakeLLM), so these
tests check everything around the LLM - the guards, the twin's check, the repair loop, the hand-off format.

Run from the repository root:  python -m pytest -q tests/test_modeler.py
Live test against VT ARC (needs the .env key and network):  RUN_LIVE=1 python -m pytest -q tests/test_modeler.py -k live
"""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.config import _parse_env_file  # noqa: E402
from agents.llm import FakeLLM, extract_json  # noqa: E402
from agents.modeler import Modeler  # noqa: E402
from agents.schemas import FunctionEdit  # noqa: E402
from agents import operations as ops  # noqa: E402

SMALL, BRUNEL = ROOT / "datasets/small", ROOT / "datasets/medium-brunel"

TAIWAN = {"disruption_name": "Taiwan capacity loss",
          "description": "Supplier S2 (Taiwan) loses 50% of its capacity in periods 3-8.",
          "start_period": 3, "end_period": 8, "known_from_period": 3,
          "details": {"disruption_type": "capacity_loss", "supplier_id": "S2", "product_id": None,
                      "impact_pct": 50, "location": "Taiwan"}}


def cap_edit(file, sid="S2", factor="0.5", var=None):
    var = var or ("k" if file == "optimization_engine.py" else "t")
    return {"file": file, "function": "offer_capacity", "implements": "S2 loses 50% in periods 3-8",
            "code": f"def offer_capacity(net, s, p, {var}):\n    cap = net.offers[(s, p)][\"capacity\"]\n"
                    f"    # DISRUPTION EDIT: {sid} loses 50% of its capacity in periods 3-8\n"
                    f"    if cap is not None and s == \"{sid}\" and 3 <= {var} <= 8:\n        return cap * {factor}\n    return cap"}


def reply(*edits, **kw):
    return json.dumps({"edits": list(edits), "data_rows": kw.get("rows", []), "cannot_express": kw.get("cannot"),
                       "notes": "secret reasoning"})


@pytest.fixture
def work(tmp_path):
    return tmp_path / "work"


# ---- parse (steps 2-3)
def parse_reply(**over):
    r = {"fields": {"disruption_name": "Taiwan capacity loss", "description": "Taiwan supplier loses half its capacity",
                    "start_period": 3, "end_period": 8, "known_from_period": None, "disruption_type": "capacity_loss",
                    "supplier_id": "S2", "product_id": None, "warehouse_id": None, "impact_pct": 50, "location": "Taiwan"},
         "quotes": {"start_period": "periods 3 to 8", "end_period": "periods 3 to 8", "impact_pct": "half its capacity",
                    "location": "Taiwan"},
         "entities": [{"mention": "supplier in Taiwan", "kind": "supplier", "id": "S2", "evidence": "S2 Taiwan"}],
         "candidates": {}, "missing": [], "questions": [], "assumptions": ["half = 50% of every product"]}
    for k, v in over.items():
        r[k] = {**r[k], **v} if isinstance(v, dict) and k in ("fields", "quotes") else v
    return "Here you go:\n```json\n" + json.dumps(r) + "\n```"


REPORT = "Our supplier in Taiwan lost half its capacity in periods 3 to 8."


def test_parse_ready_with_confirmation_text(work):
    res = Modeler(FakeLLM([parse_reply()]), work=work).parse(REPORT, SMALL)
    assert res.status == "ready_for_confirmation", res
    assert res.template["details"]["supplier_id"] == "S2" and res.template["start_period"] == 3
    assert "S2 (Supplier B, Taiwan)" in res.confirmation_text and "50% lost" in res.confirmation_text
    assert "Please confirm: half = 50%" in res.confirmation_text


def test_parse_never_keeps_values_the_user_did_not_say(work):
    """The LLM fills the start period but the user never said it: it becomes a question."""
    res = Modeler(FakeLLM([parse_reply(quotes={"start_period": "starting next Monday"})]), work=work).parse(REPORT, SMALL)
    assert res.status == "needs_clarification" and res.template["start_period"] is None
    assert any("start period" in q for q in res.questions)


def test_parse_rejects_hallucinated_ids(work):
    bad = parse_reply(fields={"supplier_id": "S9"},
                      entities=[{"mention": "supplier in Taiwan", "kind": "supplier", "id": "S9", "evidence": ""}])
    res = Modeler(FakeLLM([bad]), work=work).parse(REPORT, SMALL)
    assert res.status == "needs_clarification" and res.template["details"]["supplier_id"] is None
    assert any("S9 is not a supplier" in f for f in res.findings)


def test_parse_asks_when_several_ids_fit(work):
    amb = parse_reply(fields={"supplier_id": None}, entities=[], candidates={"our Asian supplier": ["S1", "S2"]})
    res = Modeler(FakeLLM([amb]), work=work).parse("Our Asian supplier lost half its capacity in periods 3 to 8.", SMALL)
    assert res.status == "needs_clarification" and any("S1, S2" in q for q in res.questions)


def test_parse_retries_malformed_json(work):
    res = Modeler(FakeLLM(["I think it is Taiwan.", parse_reply()]), work=work).parse(REPORT, SMALL)
    assert res.status == "ready_for_confirmation"


# ---- draft (steps 6-7)
def test_draft_repairs_after_guard_error_and_passes_check(work):
    """Attempt 1 invents supplier S9 (refused before anything runs); attempt 2 is right and passes the twin's check."""
    fake = FakeLLM([reply(cap_edit("optimization_engine.py", "S9"), cap_edit("world.py", "S9")),
                    reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))])
    res = Modeler(fake, work=work).draft(TAIWAN, SMALL)
    assert res.status == "ready_for_review", res.message
    assert "unknown ID(s) S9" in res.attempts[0].guard_errors[0]
    assert "unknown ID(s) S9" in fake.calls[1][1]["content"]           # the error went into the fresh prompt
    assert res.check_report["changes"]["world_parameters"] == ["offer_capacity[S2,P1] periods 3-8: 80 -> 40"]
    assert "+    # DISRUPTION EDIT" in res.diff
    pkt = res.skeptic_packet()
    assert "secret reasoning" not in json.dumps(pkt) and pkt["check"]["ok"]


def test_draft_blocks_relaxation(work):
    """Raising another supplier's capacity to 'help' is refused even though the twin's check passes."""
    sneaky = {"file": "world.py", "function": "supplier_capacity", "implements": "",
              "code": "def supplier_capacity(net, s, t):\n    # DISRUPTION EDIT: more room at S1\n"
                      "    c = net.suppliers[s][\"total_capacity\"]\n    return c * 2 if s == \"S1\" and c is not None else c"}
    good = reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))
    res = Modeler(FakeLLM([reply(cap_edit("optimization_engine.py"), cap_edit("world.py"), sneaky), good]),
                  work=work).draft(TAIWAN, SMALL)
    assert res.status == "ready_for_review"
    assert any("RELAXATION" in e and "supplier_capacity[S1]" in e for e in res.attempts[0].check_errors)


def test_draft_refuses_editing_the_mechanics(work):
    e = {"file": "optimization_engine.py", "function": "solve_window", "implements": "",
         "code": "def solve_window(net, t0, inventory, pipeline):\n    # DISRUPTION EDIT\n    return {}"}
    res = Modeler(FakeLLM([reply(e)] * 2), max_attempts=2, work=work).draft(TAIWAN, SMALL)
    assert res.status == "check_failed" and "may not be edited" in res.attempts[0].guard_errors[0]


def test_guard_catches_io_and_writes_to_net():
    code = ("def lead_time(net, s, w, k):\n    # DISRUPTION EDIT: x\n    import os\n"
            "    net.lanes[(s, w)]['lead'] = 3\n    return open('x').read()")
    errs = ops.guard_edit(FunctionEdit(file="optimization_engine.py", function="lead_time", code=code), {"S1"})
    text = " ".join(errs)
    assert "imports are not allowed" in text and "must not modify `net`" in text and "open() is not allowed" in text


def test_infeasible_rule_is_reported_not_relaxed(work):
    rule = {"file": "optimization_engine.py", "function": "extra_constraints", "implements": "buy 10000 from S1",
            "code": "def extra_constraints(h, x, I, u, net, K):\n    # DISRUPTION EDIT: at least 10000 units from S1\n"
                    "    vs = [v for (s, p, w, k), v in x.items() if s == \"S1\" and k == K[0]]\n"
                    "    h.addConstr(sum(vs) >= 10000, name=\"s1_minimum\")"}
    t = {**TAIWAN, "disruption_name": "S1 minimum", "start_period": 0, "end_period": 11, "known_from_period": 0}
    fake = FakeLLM([reply(rule)])
    res = Modeler(fake, work=work).draft(t, SMALL)
    assert res.status == "infeasible" and "s1_minimum" in res.message
    assert len(fake.calls) == 1                                          # no attempt to loosen it


def test_cannot_express_goes_to_developer_review(work):
    res = Modeler(FakeLLM([reply(cannot="needs warehouse transfers")]), work=work).draft(TAIWAN, SMALL)
    assert res.status == "cannot_express" and "warehouse transfers" in res.message


def test_brunel_outage_with_unlimited_offers(work):
    """PLANT02's offers have no per-product limit: the outage must cut its shared total (and return 0)."""
    def fn(file, name, base_expr, args, var):
        return {"file": file, "function": name, "implements": "PLANT02 outage periods 14-27",
                "code": f"def {name}({args}):\n    cap = {base_expr}\n    # DISRUPTION EDIT: PLANT02 outage, periods 14-27\n"
                        f"    if s == \"PLANT02\" and 14 <= {var} <= 27:\n        return 0.0\n    return cap"}
    edits = [fn("optimization_engine.py", "supplier_capacity", 'net.suppliers[s]["total_capacity"]', "net, s, k", "k"),
             fn("world.py", "supplier_capacity", 'net.suppliers[s]["total_capacity"]', "net, s, t", "t"),
             fn("optimization_engine.py", "offer_capacity", 'net.offers[(s, p)]["capacity"]', "net, s, p, k", "k"),
             fn("world.py", "offer_capacity", 'net.offers[(s, p)]["capacity"]', "net, s, p, t", "t")]
    t = {"disruption_name": "PLANT02 outage", "description": "PLANT02 processes no orders in periods 14-27.",
         "start_period": 14, "end_period": 27, "details": {"disruption_type": "outage", "supplier_id": "PLANT02"}}
    res = Modeler(FakeLLM([reply(*edits)]), work=work).draft(t, BRUNEL)
    assert res.status == "ready_for_review", res.message + str(res.attempts[-1].check_errors)
    assert any(ln.startswith("supplier_capacity[PLANT02] periods 14-27: 138 -> 0")
               for ln in res.check_report["changes"]["world_parameters"])
    assert not res.findings                                              # nothing out of scope, no relaxation


def test_revise_starts_a_new_round_with_objections(work):
    fake = FakeLLM([reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))] * 2)
    m = Modeler(fake, work=work)
    r1 = m.draft(TAIWAN, SMALL)
    r2 = m.revise(r1, ["state the template line in each DISRUPTION EDIT comment"])
    assert r2.round == 2 and r2.draft_folder.endswith("round_2")
    assert "SKEPTIC'S OBJECTIONS" in fake.calls[1][1]["content"]


# ---- plumbing
def test_missing_environment_fails_once_without_calling_llm(work, monkeypatch):
    """A wrong Python environment is reported once, instead of failing all repair attempts with 'check crashed'."""
    import agents.modeler as modeler_mod
    monkeypatch.setattr(modeler_mod, "_missing_check_modules", lambda: ["simpy"])
    fake = FakeLLM([])
    res = Modeler(fake, work=work).draft(TAIWAN, SMALL)
    assert res.status == "environment_error" and "simpy" in res.message
    assert fake.calls == []


def test_env_file_parsing(tmp_path):
    f = tmp_path / ".env"
    f.write_text('# c\nVT_ARC_API_KEY="sk-abc"\nexport LLM_MODEL=auto # pick best\nEMPTY=\n')
    assert _parse_env_file(f) == {"VT_ARC_API_KEY": "sk-abc", "LLM_MODEL": "auto", "EMPTY": ""}


def test_extract_json_tolerates_text_and_braces_in_strings():
    assert extract_json('ok: {"a": "x}y", "b": {"c": 1}} trailing') == {"a": "x}y", "b": {"c": 1}}


@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call VT ARC")
def test_live_parse_and_draft_small(work):
    m = Modeler(work=work)
    p = m.parse("Our supplier in Taiwan lost 50% of its capacity from period 3 to period 8. "
                "It affects all its products and we learn about it in period 3.", SMALL)
    assert p.status == "ready_for_confirmation", (p.questions, p.findings)
    assert p.template["details"]["supplier_id"] == "S2"
    r = m.draft(p.template, SMALL)
    assert r.status == "ready_for_review", (r.message, [a.guard_errors + a.check_errors for a in r.attempts])


def test_parse_ignores_questions_the_disruption_does_not_need(work):
    """The LLM asks about a warehouse for a supplier capacity loss: not needed, so it does not block."""
    over = parse_reply(missing=["warehouse_id"],
                       questions=["Does this disruption involve any warehouse (W1 or W2)?"])
    res = Modeler(FakeLLM([over]), work=work).parse(REPORT, SMALL)
    assert res.status == "ready_for_confirmation" and res.questions == []
