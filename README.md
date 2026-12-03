# Supply chain digital twin

A procurement digital twin: an optimization model decides how much of each product to buy from each supplier for each warehouse, a SupplyNetPy simulation plays those decisions out day by day, and the planner re-optimizes every period from the simulated state.

**Disruptions are code, not data.** A disruption of any shape is a scenario folder holding edited copies of two files:
- `optimization_engine.py`: what the planner believes;
- `world.py`: what is really true.

Deterministic checks verify the edit before it runs. The modeler agent writes these edits; see [AGENT_GUIDE.md](AGENT_GUIDE.md) for the contract.

The same model and code run for every dataset; only the data changes.

| Level | Dataset | Data | Products | Suppliers | Warehouses / demand points | Routes | Periods | Runs | Time per disruption |
|---|---|---|---|---|---|---|---|---|---|
| small | `small` | generated (extends the earlier small example) | 2 | 3 | 2 | 10 | 12 weeks | 50 | about 2 s |
| medium | `medium-supplygraph` | SupplyGraph (FMCG company, Bangladesh) | 40 | 25 | 13 storage locations | 2,755 | 56 days | 10 | about 115 s (31 parallel workers) |
| medium | `medium-brunel` | Brunel logistics dataset (1 unit = 1 order) | 20 families | 19 plants | 10 customer points | 105 | 56 days | 10 | about 9 s |
| hard | – | not built yet | | | | | | | |

## Quick start

```bash
cd digital_twin
# environment: Python 3.12, exact tested versions (requirements.txt lists the direct dependencies)
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements-lock.txt

python -m adapters.generated        # builds datasets/small from raw_data/generated/small
python -m adapters.supplygraph      # builds datasets/medium-supplygraph from raw_data/SupplyGraph
python -m adapters.brunel           # builds datasets/medium-brunel from raw_data/Brunel

python -m twin.cli check --dataset datasets/small --scenario scenarios/small/taiwan_capacity_loss
python -m twin.cli run   --dataset datasets/small --scenario scenarios/small/taiwan_capacity_loss
python -m twin.cli run   --dataset datasets/medium-supplygraph --scenario scenarios/medium-supplygraph/plant_2115_capacity_loss
python -m twin.cli run   --dataset datasets/medium-brunel --scenario scenarios/medium-brunel/plant02_outage
python -m twin.cli new   --dataset datasets/small --name my_disruption   # new scenario folder to edit

python -m pytest -q tests           # 28 tests
```

Each run writes `outputs/<dataset>/<scenario>/sim_results.json` and `twin_results.png`; `check` writes `check_report.json` there. Options: `--runs N`, `--seed N`, `--workers N` (results do not depend on the number of workers), `--no-figure`, `--out PATH`.

## Streamlit interface

```bash
streamlit run ui/app.py --server.port 8766 --server.address 127.0.0.1   # any free port; 8501 is taken on the shared server
```

It needs the VT ARC key in `.env` (see `agents/README.md`). The page takes you through these steps:

1. **Describe:** pick the supply chain and type the disruption in plain words.
2. **Clarify:** the modeler asks about anything missing, and you answer.
3. **Approve:** a pop-up shows how the disruption was understood (text written by code, not by the LLM). Approve it or send a correction.
4. **Model change and independent review:** the modeler edits the planning model and the simulation; the deterministic checks run; the read-only skeptic approves or rejects against the confirmed template, base files, diff and check facts. A rejection goes back to the modeler as objections for a fresh round, up to the round cap. The page shows what changed, the check results, a one-run preview, the code diff, and the skeptic's verdict.
5. **Simulate:** runs the twin (normal conditions, no re-plan, re-planned) and shows the results in tabs: headline metrics and cost range, demand served by product and by customer, served-vs-lost and refused orders over time, and supplier mix and order plans. Simulation is enabled only after skeptic approval.
6. **Explain:** the read-only interpreter explains the run in plain language. Every number is cited to a deterministic fact built from `sim_results.json`, so the text cannot invent a result. Follow-up questions about the logic are answered from the same facts; what-if requests go back to the modeler.

**Not built yet:** the orchestrator's commit. The page says so where it would go.

Drafts, templates and runs go to `work/` (git-ignored). The offline UI test is `tests/test_ui.py`, which uses scripted LLM replies.

## Version control

**Automated tests (CI):** `.github/workflows/tests.yml` runs the offline test suite on every pull request and every push to `main`. It installs `requirements-lock.txt` with Python 3.12, uses no API key, and shows a check mark or a cross on the pull request.

This folder is a git repository; its default branch is `main`.

- **`main`** holds the base model: the base `twin/optimization_engine.py` and `twin/world.py`, the datasets, and the demonstration scenarios. Disruptions are never edited on `main`.
- **One branch per scenario,** `scenario/<dataset>/<name>`, created from `main`. It holds only the new folder `scenarios/<dataset>/<name>/` and its outputs, so its diff against `main` is exactly the disruption.
- **Commits are made by the orchestrator only,** after `check` passes and the skeptic approves. `sim_results.json` records the content hashes of the model files that ran (`model_version`).
- **The raw source data is in `raw_data/`** (see `raw_data/README.md`): the generated small example, a copy of SupplyGraph (github.com/CIOL-SUST/SupplyGraph, commit 0e6d010, LGPL-2.1) and the Brunel workbook. The adapters rebuild `datasets/` from it; the built datasets are committed too.

## How it works

```
dataset (canonical CSVs) ──► schema.load_dataset ──► Network
scenario folder: template.json + edited optimization_engine.py + edited world.py (+ data/)
        ──► check.py (compile, signatures, every parameter evaluated, test run) ──► check_report.json
                                                   │
          ┌─────────────────── scenarios.run: nominal / do nothing / recovery ───────────────────┐
          │  simulation.run_once (SupplyNetPy, time unit = day)                                  │
          │     every period: state (inventory, orders in transit) ─► planner ─► orders          │
          │     real suppliers confirm orders (world.confirm_orders); the rest is refused        │
          │     customers draw random demand; unmet units are lost                               │
          └──────────────────────────────────────────────────────────────────────────────────────┘
                                                   │
                                   metrics ─► sim_results.json ─► viz ─► twin_results.png
```

| Module | Role |
|---|---|
| `twin/schema.py` | canonical data model, loader and checks (IDs, routes, lookahead longer than lead times) |
| `twin/optimization_engine.py` | **editable**: the planner's parameters (one function each), extra-constraint hook, and the LP for one window (named highspy variables, HiGHS) |
| `twin/world.py` | **editable**: the real world's parameters, the supplier confirmation rule, one-off event processes |
| `twin/models.py` | loads model files by path (base and scenario side by side), scenario folders, template fields |
| `twin/check.py` | deterministic checks of a scenario and the factual list of what it changes |
| `twin/planner.py` | rolling planner (state → LP of the right model file → this period's orders); fixed planner for "do nothing" |
| `twin/demand.py` | random demand shocks, the same draws in every scenario of a run |
| `twin/simulation.py` | SupplyNetPy mechanics (network per product, planner in the loop); reads all truth from the world file |
| `twin/scenarios.py` | the three scenarios, parallel runs, aggregation into `sim_results.json` |
| `twin/viz.py`, `twin/cli.py` | results figure, command line |
| `agents/interpreter.py`, `agents/results_facts.py` | read-only, cited plain-language explanation of `sim_results.json` and follow-up questions |
| `adapters/generated.py`, `adapters/supplygraph.py`, `adapters/brunel.py` | build the three datasets and their `ASSUMPTIONS.md` |

### Data format (every dataset)
`products.csv`, `suppliers.csv`, `supplier_products.csv`, `warehouses.csv`, `lanes.csv`, `demand.csv` (mean and sd per warehouse and product), `initial_inventory.csv`, `params.json`, and an `ASSUMPTIONS.md` listing every taken, derived and generated value. Optional capacities (per supplier–product, per supplier, per warehouse) are left blank when they don't apply.

### Optimization model
The full mathematical form is in the docstring of `twin/optimization_engine.py`. In short, it decides `x[s,p,w,t]`, units of product p bought from supplier s for warehouse w at the start of period t, plus inventory `I` and lost sales `u`. It minimizes purchase + transport + holding + lost-sale penalty, subject to inventory balance with lead times, supplier–product capacity, shared supplier capacity, and warehouse capacity. The planner solves it over a lookahead window (4 weeks small, 14 days medium-supplygraph, 21 days medium-brunel) and places only the current period's orders. It plans for `mean + 1.0 × sd` of demand (`demand_forecast`, `planning_safety_factor`) and never sees future actual demand. Every input is read through a parameter function of period k, so a disruption can make any input change over time.

### Simulation
SupplyNetPy nodes carry one product, so each supplier–product pair is a supplier node and each warehouse–product pair is a warehouse node, joined by one link per route. Every true value comes from the world file, period by period:
- capacities: production rate, plus the stock trimmed at each period start;
- lead time: of the period of shipping;
- demand mean and sd;
- prices: of the period of ordering;
- initial stock.

Each period:
1. Arrivals land.
2. The planner orders.
3. The **real suppliers confirm the orders** (`world.confirm_orders`; the base rule is the LP's capacity limits) and refuse the rest.
4. One customer order of the period's random size arrives (`consume_available`: what is in stock is delivered, the rest is lost).

`world.extra_processes` can add one-off events.

### Scenarios
| | Real world (simulation) | Orders come from |
|---|---|---|
| nominal | base `world.py`, base data | rolling LP with the base `optimization_engine.py` |
| do_nothing | scenario `world.py` (+ its `data/`) | **the nominal scenario's orders of the same run, replayed unchanged**; suppliers refuse what they cannot deliver |
| recovery | scenario `world.py` (+ its `data/`) | rolling LP with the base engine until `known_from_period`, then the scenario's engine (+ its `data/`) |

The demonstration scenarios in `scenarios/` are capacity losses. The tests also run disruptions of other shapes, written exactly as the agent would write them:
- demand surge combined with a shipping delay;
- lane closure;
- warehouse fire;
- emergency supplier added through `data/`;
- a sourcing rule added as a constraint;
- late discovery;
- belief that differs from the truth;
- an infeasible rule, which is reported with the conflicting constraints.

## Results so far

**small** (50 runs; periods numbered from 0; nominal: cost $21,686, 2.4 lost units, fill 99.9%)

| Disruption | Do nothing: fill · lost · cost | Recovery: fill · lost · cost |
|---|---|---|
| Taiwan −50%, periods 3–8 | 89.1% · 209 · $29,005 | 99.8% · 3 · $21,525 |
| Vietnam −40%, periods 2–7 | 96.3% · 70 · $24,150 | 99.7% · 5 · $21,283 |
| Mexico, no product B, periods 4–7 | 93.3% · 128 · $27,160 | 93.2% · 129 · $27,089 |

The Mexico outage cannot be recovered: no other supplier has spare product-B capacity.

**medium-supplygraph** (10 runs; nominal: cost $7.74M, 197,844 lost units, fill 90.6%)

| Disruption | Do nothing: fill · lost · cost | Recovery: fill · lost · cost |
|---|---|---|
| Plant 2115 −60%, days 14–34 | 89.3% · 223,466 · $7.88M | 89.4% · 222,960 · $7.88M |
| Plant 2119 outage, days 14–27 | 89.2% · 227,000 · $7.90M | 89.2% · 226,353 · $7.91M |

Re-planning barely helps here: capacity was set at average production (total capacity only 1.05× demand), so the other plants have no spare capacity to take over. See `datasets/medium-supplygraph/ASSUMPTIONS.md`.

**medium-brunel** (10 runs; nominal: cost $99.24M, 134 lost orders, fill 99.8%)

| Disruption | Do nothing: fill · lost · cost | Recovery: fill · lost · cost |
|---|---|---|
| PLANT03 −30%, days 14–34 | 94.9% · 3,326 · $111.8M | 94.9% · 3,279 · $111.9M |
| PLANT02 outage, days 14–27 | 97.8% · 1,451 · $99.8M | 99.8% · 134 · $99.3M |

PLANT03 is the only plant for about 75% of orders, so its loss cannot be rerouted. PLANT02's families can also be made at PLANT03 and PLANT10, so re-planning recovers fully.

## Not built yet
The orchestrator's commit step, the interpreter's separate auditor, SQLite store, transfers between warehouses, and the hard level.
