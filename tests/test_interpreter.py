"""Offline tests for the interpreter and its deterministic fact sheet. No network: FakeLLM is used."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.interpreter import Interpreter, save_interpretation  # noqa: E402
from agents.llm import FakeLLM, LLMUnavailable, _Base  # noqa: E402
from agents.results_facts import build_facts, extract_numbers, load_run  # noqa: E402
from agents.schemas import InterpreterClaim, InterpreterReply  # noqa: E402

RUN = ROOT / "outputs/small/taiwan_capacity_loss/sim_results.json"
SCENARIO = ROOT / "scenarios/small/taiwan_capacity_loss"


@pytest.fixture
def work(tmp_path):
    return tmp_path / "work"


def sheet():
    return build_facts(load_run(RUN))


def reply_json(claims, headline="Recovery result.", caveats=(), follow_ups=(), needs_modeler=None):
    rows = []
    for item in claims:
        text, refs = item[0], item[1]
        metrics = item[2] if len(item) > 2 else []
        rows.append({"text": text, "evidence_refs": list(refs), "metrics": list(metrics)})
    return json.dumps({
        "headline": headline,
        "claims": rows,
        "caveats": list(caveats),
        "follow_up_questions": list(follow_ups),
        "needs_modeler": needs_modeler,
    })


def valid_reply():
    facts = sheet().by_id()
    return reply_json(
        [(facts["C1"].text, ["C1"], ["lost_units_avoided", "fill_change_points", "cost_change"]),
         (facts["R1"].text, ["R1"], ["fill_rate", "lost_units", "total_cost", "runs"])],
        caveats=["The run is re-planned versus keeping the original plan."])


def problems(text, refs, metrics=()):
    return Interpreter._validation_problems(
        InterpreterReply(headline="Result.",
                         claims=[InterpreterClaim(text=text, evidence_refs=list(refs), metrics=list(metrics))]),
        sheet())


class DownLLM(_Base):
    role = "interpreter"
    model = "down"

    def chat(self, messages, **kw):
        raise LLMUnavailable("interpreter endpoint unavailable")


# ---- fact sheet
def test_fact_sheet_has_the_promised_ids_and_numbers():
    facts = sheet()
    ids = {f.id for f in facts.facts}
    assert {"T1", "N1", "D1", "R1", "C1", "S1", "S2", "K1", "U1", "H1", "V1"} <= ids
    assert {"S1", "S2", "S3"} <= facts.known_ids
    c1 = facts.by_id()["C1"]
    assert {"lost_units_avoided", "fill_change_points", "cost_change"} <= {m.name for m in c1.metrics}
    assert any(abs(v - 205.993) < 0.01 for v in c1.values)       # lost units avoided
    assert any(abs(v - (-7479.985)) < 0.01 for v in c1.values)   # cost change
    assert facts.unknown_ids("S9 supplied more than CO2.") == ["S9"]


def test_fact_sheet_kpis_match_the_ui_definitions():
    from ui.results_views import recovery_kpis
    result = load_run(RUN)
    facts = build_facts(result)
    kpis = recovery_kpis(result)
    k1 = facts.by_id()["K1"]
    assert any(abs(v - kpis["threshold"]) < 1e-9 for v in k1.values)
    for scenario in ("do_nothing", "recovery"):
        value = kpis["time_to_normal"][scenario]
        if value is not None:
            assert float(value) in k1.values
    assert "normal conditions 0" in k1.text.lower()


def test_model_sources_are_attached_when_a_scenario_is_given():
    facts = build_facts(load_run(RUN), SCENARIO)
    assert {"BASE_ENGINE", "SCENARIO_ENGINE", "BASE_WORLD", "SCENARIO_WORLD"} <= set(facts.model_sources)
    assert "DISRUPTION EDIT" in facts.model_sources["SCENARIO_ENGINE"]


# ---- explain
def test_valid_explanation_is_grounded(work):
    fake = FakeLLM([valid_reply()])
    res = Interpreter(fake, work=work).explain(RUN)
    assert res.status == "ok" and not res.fallback
    assert res.model == "fake" and res.citations == ["C1", "R1"]
    assert all(claim.evidence_refs for claim in res.claims)
    assert res.evidence["C1"] == sheet().by_id()["C1"].text
    assert "BASE AND MODIFIED MODEL FILES" not in fake.calls[0][1]["content"]   # no scenario folder given


def test_explanation_includes_the_models_when_supplied(work):
    fake = FakeLLM([valid_reply()])
    Interpreter(fake, work=work).explain(RUN, SCENARIO)
    assert "BASE AND MODIFIED MODEL FILES" in fake.calls[0][1]["content"]


def test_invented_number_is_rejected_and_falls_back(work):
    bad = reply_json([("Re-planning lowered total cost by 999,999 dollars.", ["C1"], ["cost_change"])])
    res = Interpreter(FakeLLM([bad, bad]), work=work, max_retries=1).explain(RUN)
    assert res.status == "invalid" and res.fallback
    assert "999999" in res.message.replace(",", "")
    assert any("C1" in claim.evidence_refs for claim in res.claims)


def test_wrong_metric_is_rejected():
    # 206.0 is in C1, but it is lost units avoided, not a cost.
    problem = problems("Re-planning lowered total cost by 206.0 dollars.", ["C1"], ["cost_change"])
    assert any("206" in p and "cost_change" in p for p in problem)


def test_wrong_direction_is_rejected():
    problem = problems("Re-planning increased total cost by 7,480.", ["C1"], ["cost_change"])
    assert any("negative" in p and "increased" in p for p in problem)


def test_unknown_id_is_rejected_but_prose_acronyms_are_allowed():
    problem = problems("S9 supplied more units.", ["S2"])
    assert any("unknown id" in p and "S9" in p for p in problem)
    assert problems("The CO2 target is in the plan.", ["C1"]) == []


def test_number_parser_does_not_treat_word_letters_as_suffixes():
    # "more" starts with m, "by" starts with b: neither is a magnitude suffix.
    assert extract_numbers("PLANT03 supplied 263.1 more units") == [263.1]
    assert extract_numbers("lower by $7,480") == [7480.0]
    assert round(extract_numbers("263.1 million units")[0]) == 263100000
    assert extract_numbers("10k units") == [10000.0]


def test_fallback_caveat_is_user_facing(work):
    res = Interpreter(DownLLM(), work=work).explain(RUN)
    assert "deterministically" in res.caveats[0]
    assert "metric" not in res.caveats[0] and "claim" not in res.caveats[0]


def test_malformed_json_is_reasked_then_accepted(work):
    fake = FakeLLM(["not json at all", valid_reply()])
    res = Interpreter(fake, work=work, max_retries=1).explain(RUN)
    assert res.status == "ok" and len(fake.calls) == 2


def test_llm_unavailable_returns_a_deterministic_fallback(work):
    res = Interpreter(DownLLM(), work=work).explain(RUN)
    assert res.status == "llm_unavailable" and res.fallback
    assert res.claims and all(claim.evidence_refs for claim in res.claims)
    assert "deterministically" in res.caveats[0]


# ---- follow-up questions
def test_answer_rebuilds_the_context_and_includes_the_question(work):
    fake = FakeLLM([valid_reply()])
    res = Interpreter(fake, work=work).answer("Which supplier took over?", RUN,
                                              history=[{"question": "What was lost?", "answer": "206 units"}])
    assert res.status == "ok" and res.question == "Which supplier took over?"
    prompt = fake.calls[0][1]["content"]
    assert "USER QUESTION" in prompt and "Which supplier took over?" in prompt
    assert "EARLIER QUESTIONS" in prompt and "What was lost?" in prompt


def test_change_request_is_sent_back_to_the_modeler(work):
    fake = FakeLLM([reply_json([], headline="That is a change.", needs_modeler="This asks for a new plan.")])
    res = Interpreter(fake, work=work).answer("What if we add a new supplier?", RUN)
    assert res.status == "needs_modeler" and "new plan" in res.message
    assert res.claims == []


def test_save_interpretation_writes_outside_the_scenario(work):
    res = Interpreter(FakeLLM([valid_reply()]), work=work).explain(RUN)
    assert len(res.run_sha256) == 64 and res.fact_version == "2"
    path = save_interpretation(res, RUN, work)
    assert path.exists() and path.parent.name == "small"
    assert res.saved_path == str(path)
    assert json.loads(path.read_text())["status"] == "ok"


def test_saved_explanation_is_reused_for_the_same_run(work):
    first = Interpreter(FakeLLM([valid_reply()]), work=work).explain(RUN)
    path = save_interpretation(first, RUN, work)
    second_fake = FakeLLM([])
    second = Interpreter(second_fake, work=work).explain(RUN)
    assert second.status == "ok" and second_fake.calls == []
    assert second.run_sha256 == first.run_sha256 and second.saved_path == str(path)


@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="set RUN_LIVE=1 to call VT ARC")
def test_live_explain_small_taiwan(work):
    res = Interpreter(work=work).explain(RUN, SCENARIO)
    assert res.status == "ok", (res.status, res.message)
    assert res.claims and all(claim.evidence_refs for claim in res.claims)
    assert res.citations
