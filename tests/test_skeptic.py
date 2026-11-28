"""Offline tests for the skeptic and the bounded modeler/skeptic loop. No network: FakeLLM is used."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from agents.llm import FakeLLM  # noqa: E402
from agents.modeler import Modeler  # noqa: E402
from agents.review import review_and_revise  # noqa: E402
from agents.schemas import ModelerResult  # noqa: E402
from agents.skeptic import Skeptic  # noqa: E402
from test_modeler import BRUNEL, SMALL, TAIWAN, cap_edit, reply  # noqa: E402


@pytest.fixture
def work(tmp_path):
    return tmp_path / "work"


def verdict_json(verdict="approve", summary="Looks right.", objections=(), warning_judgments=()):
    return json.dumps({"verdict": verdict, "summary": summary, "objections": list(objections),
                       "warning_judgments": list(warning_judgments),
                       "changed_items_reviewed": ["C1"], "residual_risks": []})


def objection(message="Change does not match the template.", severity="blocking", refs=("T1",)):
    return {"severity": severity, "category": "template_mismatch", "message": message,
            "evidence_refs": list(refs), "suggested_fix": "Apply only the confirmed disruption."}


def valid_draft(work, dataset=SMALL):
    fake = FakeLLM([reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))])
    return Modeler(fake, work=work).draft(TAIWAN, dataset)


def test_approve_valid_draft(work):
    res = valid_draft(work)
    assert res.status == "ready_for_review", res.message
    fake = FakeLLM([verdict_json()])
    out = Skeptic(fake).review(res)
    assert out.status == "approved" and out.verdict.verdict == "approve"
    assert out.model == "fake" and out.reviewed_files


def test_check_failure_skips_llm(work):
    res = ModelerResult(status="check_failed", dataset=str(SMALL), template=TAIWAN, draft_folder=str(work / "x"),
                        check_report={"ok": False, "errors": ["bad edit"]})
    fake = FakeLLM([])
    out = Skeptic(fake).review(res)
    assert out.status == "rejected" and "bad edit" in out.message
    assert fake.calls == []


def test_modeler_notes_are_not_in_the_skeptic_prompt(work):
    res = valid_draft(work)
    fake = FakeLLM([verdict_json()])
    Skeptic(fake).review(res)
    assert "secret reasoning" not in json.dumps(fake.calls[0])


def test_reject_forwards_objections_and_revises(work):
    modeler_fake = FakeLLM([reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))] * 2)
    skeptic_fake = FakeLLM([verdict_json("reject", "Wrong scope.", [objection("Wrong scope.")]),
                            verdict_json("approve")])
    review = review_and_revise(Modeler(modeler_fake, work=work), Skeptic(skeptic_fake), TAIWAN, SMALL,
                               max_rounds=2)
    assert review.status == "approved" and len(review.history) == 2
    assert any("SKEPTIC'S OBJECTIONS" in m["content"] for m in modeler_fake.calls[1])
    assert any("Wrong scope." in m["content"] for m in modeler_fake.calls[1])


def test_unknown_evidence_is_invalid(work):
    res = valid_draft(work)
    fake = FakeLLM([verdict_json("reject", objections=[objection(refs=("NOPE",))])])
    skeptic = Skeptic(fake)
    skeptic.parse_retries = 0
    out = skeptic.review(res)
    assert out.status == "invalid" and "unknown evidence" in out.message


def test_every_check_warning_must_be_judged(work):
    res = valid_draft(work)
    res = res.model_copy(deep=True)
    res.check_report["warnings"] = ["a warning the skeptic must judge"]
    fake = FakeLLM([verdict_json()])
    skeptic = Skeptic(fake)
    skeptic.parse_retries = 0
    out = skeptic.review(res)
    assert out.status == "invalid" and "missing: W1" in out.message


def test_blocking_objection_forces_reject_even_if_llm_says_approve(work):
    res = valid_draft(work)
    fake = FakeLLM([verdict_json("approve", objections=[objection()])])
    out = Skeptic(fake).review(res)
    assert out.status == "rejected" and out.verdict.verdict == "reject"


def test_advisory_only_observation_does_not_block_approval(work):
    """The skeptic is a validator: a non-blocking observation is recorded, but the draft is still approved."""
    res = valid_draft(work)
    fake = FakeLLM([verdict_json("reject", "Only an advisory observation.",
                                 objections=[objection("A fallback supplier might help.", "advisory")])])
    out = Skeptic(fake).review(res)
    assert out.status == "approved" and out.verdict.verdict == "approve"
    assert out.verdict.objections[0].severity == "advisory"


def test_skeptic_prompt_is_a_validator(work):
    res = valid_draft(work)
    fake = FakeLLM([verdict_json()])
    Skeptic(fake).review(res)
    system = fake.calls[0][0]["content"]
    assert "VALIDATOR" in system and "alternative valid" in system


def test_round_limit_reports_open_objections(work):
    modeler_fake = FakeLLM([reply(cap_edit("optimization_engine.py"), cap_edit("world.py"))] * 2)
    bad = verdict_json("reject", "Still wrong.", [objection("Still wrong.")])
    review = review_and_revise(Modeler(modeler_fake, work=work), Skeptic(FakeLLM([bad, bad])), TAIWAN, SMALL,
                               max_rounds=2)
    assert review.status == "rejected" and len(review.history) == 2
    assert "Still wrong." in review.message


def test_brunel_outage_can_be_approved(work):
    def fn(file, name, base_expr, args, var):
        return {"file": file, "function": name, "implements": "PLANT02 outage periods 14-27",
                "code": f"def {name}({args}):\n    cap = {base_expr}\n"
                        f"    # DISRUPTION EDIT: PLANT02 outage, periods 14-27\n"
                        f"    if s == \"PLANT02\" and 14 <= {var} <= 27:\n        return 0.0\n    return cap"}
    edits = [fn("optimization_engine.py", "supplier_capacity", 'net.suppliers[s]["total_capacity"]', "net, s, k", "k"),
             fn("world.py", "supplier_capacity", 'net.suppliers[s]["total_capacity"]', "net, s, t", "t"),
             fn("optimization_engine.py", "offer_capacity", 'net.offers[(s, p)]["capacity"]', "net, s, p, k", "k"),
             fn("world.py", "offer_capacity", 'net.offers[(s, p)]["capacity"]', "net, s, p, t", "t")]
    t = {"disruption_name": "PLANT02 outage", "description": "PLANT02 processes no orders in periods 14-27.",
         "start_period": 14, "end_period": 27, "details": {"disruption_type": "outage", "supplier_id": "PLANT02"}}
    res = Modeler(FakeLLM([reply(*edits)]), work=work).draft(t, BRUNEL)
    assert res.status == "ready_for_review", res.message
    out = Skeptic(FakeLLM([verdict_json()])).review(res)
    assert out.status == "approved", out.message
