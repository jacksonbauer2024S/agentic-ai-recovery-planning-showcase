# Agents

Built so far: the **modeler**, the read-only **skeptic** (with a bounded review loop), and the read-only
**interpreter** (explanation and follow-up questions). The orchestrator plugs into the interfaces below.

## Setup (Windows PowerShell, from the repository root)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then put your VT ARC key in .env (never commit it; .env is in .gitignore)
python -m agents.cli ping   # shows live models, which model each agent gets, one test call
```

`LLM_MODEL=auto` picks the first live model from `LLM_MODEL_PREFERENCE` (default `GLM-5.3, DeepSeek-V4.1-Flash, gpt-oss-120b`)
and falls back to the next one when a model is busy or gone. The skeptic is given a different model from the
modeler when one is live.

## Use

```
python -m agents.cli model --dataset datasets/small "Our supplier in Taiwan lost half its capacity in weeks 4 to 9." --review
python -m agents.cli parse --dataset datasets/medium-brunel "PLANT02 is down from day 15 to day 28."
python -m agents.cli draft --dataset datasets/small --template work/templates/taiwan_capacity_loss.json
python -m agents.cli review --result work/drafts/small/taiwan_capacity_loss/round_1.result.json
python -m agents.cli interpret --run outputs/small/taiwan_capacity_loss/sim_results.json --scenario scenarios/small/taiwan_capacity_loss
python -m agents.cli ask --run outputs/small/taiwan_capacity_loss/sim_results.json "Which suppliers took over?"
python -m pytest -q tests/test_modeler.py tests/test_skeptic.py tests/test_interpreter.py     # offline (scripted LLM)
$env:RUN_LIVE="1"; python -m pytest -q tests/test_modeler.py -k live   # against VT ARC
```

Everything the modeler writes goes to `work/` (ignored by git): `work/templates/`, `work/drafts/<dataset>/<name>/round_N/`
(a normal scenario folder the twin can `check` and `run`), `round_N.result.json`, `modeler_log.jsonl` (the modeler's
reasoning, never shown to the skeptic) and `work/llm_logs/` (model, seconds and tokens per call).

## How the modeler maps to the architecture (sequence diagram steps)

| Step | Code | Guarantees |
|---|---|---|
| 2-3 parse the report | `Modeler.parse()` -> `ParseResult` | every value must be quoted from the user's words, every ID must exist; otherwise it becomes a question (no assumptions) |
| 4-5 confirm | `ParseResult.confirmation_text` (written by code, not the LLM) | orchestrator shows it in the approval pop-up |
| 6-7 draft | `Modeler.draft()` -> `ModelerResult` | only editable functions; base signatures; no unknown IDs, imports, I/O or writes to `net`; twin `check` (compile, every parameter evaluated, test simulation); no relaxation of capacities/prices/lead times; up to `MODELER_MAX_ATTEMPTS` repairs, each from a fresh prompt |
| 8-10 checks + skeptic | `Skeptic.review()` -> `SkepticResult` | read-only review of template, base files, edited files, diff, check facts and warnings; evidence ids and every warning judgment are validated in code; never sees the modeler's reasoning |
| 11 objections | `review_and_revise()` / `Modeler.revise(result, objections)` | rejected round -> fresh modeler round `round_N+1`, up to `SKEPTIC_MAX_ROUNDS`; open objections returned at the cap |
| infeasible | `status="infeasible"` | reported with the conflicting constraint names, never loosened |
| 22 follow-up | `Modeler.parse(question, dataset, previous_template=...)` | revises the confirmed template |

Modeler statuses: `ready_for_review`, `check_failed`, `infeasible`, `cannot_express` (needs a base-model change),
`llm_unavailable`, `environment_error`.

Skeptic statuses: `approved`, `rejected`, `invalid` (malformed or ungrounded verdict), `llm_unavailable`.
The review loop's final statuses: `approved`, `rejected` (round cap), or the modeler/skeptic failure status.

## Interpreter

`agents/interpreter.py` is read-only. `agents/results_facts.py` builds a fact sheet from `sim_results.json`
with stable ids (`T1`, `C1`, `S1`, `K1`, ...) and named metrics (`lost_units_avoided=206.0`,
`cost_change=-7,480`, ...): headline metrics, changes versus no re-plan, which suppliers supplied more or fewer
units, lowest-served products/customers, time to normal, cost-range overlap, and the model changes/hashes. The
LLM writes plain language only:

| Step | Code | Guarantees |
|---|---|---|
| explain | `Interpreter.explain(run, scenario_dir)` -> `InterpretationResult` | every claim cites fact ids; a claim with numbers must name the metric(s) it uses; numbers must match those metrics; metric topic keywords, entity names and signed-change direction are checked; unknown ids that match a real id shape are rejected (prose acronyms like CO2 are allowed); no model change, no re-execution |
| follow-up | `Interpreter.answer(question, run, ...)` | the full fact sheet is rebuilt every turn (no chat-history drift); what-if/change requests return `needs_modeler` |
| failure | deterministic fallback | if the model is unavailable or stays invalid, the same facts are rendered as a code-built summary |
| caching | `run_sha256` + `fact_version` | `explain`/`answer` reuse a saved explanation for the same run; fallbacks and stale fact sheets are not reused |

`save_interpretation()` writes the result under `work/interpretations/<dataset>/` and records its path, never
into a scenario folder. `python -m agents.cli interpret ... --json` prints the structured result.
`tests/test_interpreter.py` runs offline with `FakeLLM`; a live check is available with `RUN_LIVE=1`.

## For the orchestrator (not built here)

The modeler never commits and never writes under `scenarios/`. After the skeptic approves, the orchestrator copies
`result.draft_folder` to `scenarios/<dataset>/<name>/` on branch `scenario/<dataset>/<name>`, commits, and runs
`python -m twin.cli run`. The data source is `twin.schema.load_dataset`; a SQLite loader that returns the same
`Network` can replace it without changing the modeler.
