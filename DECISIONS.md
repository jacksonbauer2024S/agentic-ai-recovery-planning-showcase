# Decision log and work record

What was built, the decisions behind it (who made them), and what to keep in mind. Newest first.

## 2026-12-01 (later): interpreter hardening

### What was done
1. **Metric-bound numeric validation.** Facts now expose named metrics (for example
   `[C1 | lost_units_avoided=206.0, cost_change=-7,480]`). A claim with numbers must name the metrics it uses;
   code checks the numbers against those metrics, the metric's topic keyword, any entity in the metric name
   (`units_received[S1]`), and the direction of signed change metrics. A correct number attached to the wrong
   metric or the wrong direction is now rejected.
2. **ID-shape filtering.** Unknown-id checks use the shapes of ids that exist in the dataset, so `S9`/`PLANT99`
   are rejected while prose acronyms such as `CO2` are allowed.
   The number parser also requires a real magnitude suffix: `263.1 more units` stays 263.1, while
   `263.1 million units` becomes 263,100,000. It no longer reads the `m` in "more" or the `b` in "by" as a suffix.
3. **Provenance and caching.** `InterpretationResult` now records the run `sha256`, the fact-sheet version and the
   saved path. `explain()`/`answer()` reuse a saved explanation for the same run unless it was a fallback or the
   fact sheet changed. `work/interpretations/` is the cache and audit trail.
4. **Correctness/wording fixes.** `K1` reports normal conditions as 0 periods to normal; `T1` no longer repeats
   the disruption window when the template description already states it; labels match the UI ("Disruption,
   no re-plan", "Disruption, re-planned").
5. **CLI/UI polish.** `interpret`/`ask` accept `--json` and report an unreadable run file cleanly; the UI
   disables new explanations without an API key and shows the saved interpretation path.
6. **Tests:** 94 passed, 2 skipped. New tests cover wrong metric, wrong direction, prose acronyms, the number
   parser, provenance, cache reuse and the K1 nominal fix.

### Things to keep in mind
- Direction checking is applied only when a claim names a single signed-change metric; multi-metric sentences
  are checked by keyword and value instead, to avoid false positives.
- A cached explanation is reused only when the run fingerprint and fact-sheet version match and it is not a
  deterministic fallback.
- The separate interpreter auditor from the project document is still the planned next step; deterministic
  guards cannot verify unquantified causal claims.

## 2026-12-01: the interpreter agent (read-only, cited explanations)

### What was done
1. **`agents/results_facts.py`** builds a deterministic fact sheet from `sim_results.json` with stable ids:
   - `T1` disruption; `N1-D3`/`R1-R3` per-scenario headline, cost breakdown and 5-95% range;
   - `C1` re-plan vs no re-plan, `C2`/`C3` vs normal conditions;
   - `S1` largest suppliers, `S2`/`S3` suppliers that supplied more/fewer units, `S4` the disrupted supplier;
   - `P1`/`W1` lowest-served products/customers; `K1-K4` time to normal, lost before/after/peak;
   - `U1` cost-range overlap; `H1` model changes; `V1` model file hashes.
   It also computes "which suppliers take over" and the recovery KPIs in code (same time-to-normal definition
   as `ui/results_views.recovery_kpis`).
2. **`agents/interpreter.py` + `agents/interpreter_prompts.py`** add the read-only interpreter:
   - `explain(run, scenario_dir)` and `answer(question, run, ...)`;
   - every claim must cite fact ids, every number must match the cited facts, unknown IDs are rejected;
   - malformed or ungrounded replies are re-asked (`INTERPRETER_MAX_RETRIES`), then a deterministic fallback
     summary is used, so the user always gets a correct explanation;
   - what-if/change requests return `needs_modeler` instead of pretending to run.
3. **CLI:** `python -m agents.cli interpret --run ...` and `ask --run ... "question"`.
4. **Streamlit:** an Interpreter panel after the results, with an explanation button and a follow-up question
   box; cited evidence is shown in an expander.
5. **Schemas/config:** `InterpreterReply`, `InterpretationResult`; `INTERPRETER_MAX_RETRIES` and
   `INTERPRETER_MAX_CONTEXT_CHARS`.
6. **Tests:** `tests/test_interpreter.py` (12 offline tests with `FakeLLM`, 1 live test gated by `RUN_LIVE=1`);
   the UI test also clicks through the explanation. Full suite: 89 passed, 2 skipped.

### Decisions I made (change any of them)
| Topic | Choice |
|---|---|
| Grounding | the LLM writes prose only; all ids, numbers, takeover and KPIs come from `results_facts` |
| Context | compact fact sheet plus model changes and base/modified model text (capped, 60k chars default), not raw `sim_results.json` |
| Follow-ups | rebuild the full context every turn; cap history to 5 earlier questions; what-if goes to the modeler |
| Failure | deterministic fallback summary with citations when the model is down or its reply stays invalid |
| Auditor | still planned: this build validates citations/numbers in code; a separate LLM auditor is the next mitigation |
| Dependencies | none added; the interpreter uses the existing ARC client, Pydantic and `numpy` |

### Things to keep in mind
- **Qualitative causation is not verifiable.** The facts show that a supplier supplied more units, not why; the
  prompt and facts say "supplied more", never "covered the outage because…".
- **Numeric guard tolerance** is 1 unit or 1% (to allow rounding). It catches invented totals but is not a
  proof of every qualitative claim.
- **`sim_results.json` does not store the scenario folder path.** The UI/CLI pass `--scenario` to attach the
  base and modified model text; without it the interpreter sees the change list and hashes only.
- **Cost differences inside run-to-run noise** are reported as such (`U1`), and the UI already shows the ranges.
- The interpreter never executes the model files, never imports `agents/operations.py`, and only writes
  `work/interpretations/`.
- The separate interpreter auditor named in the project document is still the planned next step.

## 2026-11-20: self-contained repository (environment and raw data)

### What was done
1. **Environment inside the repository:**
   - `.venv/` (git-ignored) is created with Python 3.12.7.
   - It holds exactly the same 60 package versions as the old `rp_supplynetpy_lp/.venv`.
   - These are recorded in `requirements-lock.txt`; `requirements.txt` still lists only the direct dependencies.
2. **Raw data moved into `raw_data/`** from `rp_supplynetpy_lp/data/`, with sources and licenses in `raw_data/README.md`.
   - The SupplyGraph clone's own `.git` folder is left out, so it is plain files, not a nested repository.
   - The adapters now read from `raw_data/`.
3. **Fixed the Brunel adapter.**
   - It failed with the current environment: `Series.map` with tuple keys made a MultiIndex.
   - A plain dictionary lookup replaces it, and the rebuilt dataset is byte-identical to the committed one.

### Verified with `rp_supplynetpy_lp/` renamed (unreachable)
- All three datasets rebuild from `raw_data/` with no data changes. Only the source path in `datasets/small/ASSUMPTIONS.md` changed.
- Tests: 53 passed, 1 skipped.
- Re-running two scenarios gives identical numbers. The only difference is the recorded hash of the base `optimization_engine.py`, which changed with the comments-only reading guide.

`rp_supplynetpy_lp/` is no longer needed by `digital_twin/` (it remains outside the repository as the first prototype).

## 2026-11-17: five compound disruptions for medium-brunel (branch ibrahim-dev)

Written by hand as reference scenarios (and a future test set for the modeler agent); each combines two or more
changes and exercises a different part of the twin. Folders: `scenarios/medium-brunel/compound_*/`, each with a
`notes.md`. All pass `twin.cli check`. Periods are numbered from 0; days in descriptions count from 1.

| Scenario | Components | Fill: do nothing → re-planned | Cost: do nothing → re-planned |
|---|---|---|---|
| `compound_port04_congestion` | 7 PORT04 plants: lead time +5 days, freight ×1.5, periods 14–27 | 93.0% → 93.3% | $125.2M → $115.7M |
| `compound_plant03_typhoon_rebound` | PLANT03 −40% periods 10–20, then F01 demand +30% periods 21–34 | 90.4% → 91.4% | $132.4M → $129.7M |
| `compound_plant03_outage_plant01_backup` | PLANT03 outage periods 14–27 + new offer PLANT01/F01 (1.25× price, 400/day) from period 17 via `data/` | 81.2% → 88.5% | $147.7M → $131.3M |
| `compound_peak_season_freight_crunch` | all demand +25%, all freight ×1.4, PLANT02 lead 14 → 20 days, periods 21–41 | 91.0% → 95.7% | $128.7M → $117.9M |
| `compound_f01_quality_recall_late` | 50% of F01 customer stock destroyed at period 10 + PLANT03/F01 capped at 506.5/day periods 10–19; known from period 13 | 93.3% → 93.7% | $117.2M → $116.5M |

Nominal: 99.8% fill, $99.2M. 10 runs each.

### Decisions I made (change any of them)
| Topic | Choice |
|---|---|
| Which disruptions | one per twin mechanism: multi-supplier logistics (lead time + freight), sequential supply then demand shock, outage + new supplier through `data/`, network-wide demand + logistics, stock loss event + capacity cap + late discovery |
| Planner knowledge | planner and world get the same edits (no belief ≠ truth); only the recall is discovered late (period 13) |
| Demand sd under a demand change | scaled by the square root of the demand factor (Brunel sd = sqrt(mean)) |
| Backup supplier | PLANT01 (largest, nearly idle plant), qualified after 3 days, 25% price premium, 400 of its 1,070/day |
| F01 cap in the recall | half of PLANT03's plant capacity (F01 has no own capacity in the data) |

### Things to keep in mind
- **PORT04 congestion:** re-planning barely changes lost orders (F01 can only come from PLANT03, through PORT04) but saves $9.4M: the replayed plan keeps paying 1.5× freight and holds the wrong stock.
- **Peak season:** re-planning moves volume away from PLANT02 (20-day lead time, close to the 21-day lookahead) and halves lost orders.
- **Backup:** PLANT01 supplies about 4,900 F01 orders during the outage, recovering about 4,700 of the 12,200 lost orders.
- **Recall:** even re-planned, PLANT03 refuses about 1,300 orders in periods 10–12, before the planner knows.
- The check caught one of my own edits (a planner condition still written with `t`, a `NameError` for every key) before anything ran.

## 2026-11-13 (latest): disruptions become code edits, ready for the agentic build

### What was done
1. **Disruptions are no longer in the twin's code.** The documented operation (`operations.py`, `capacity_loss`) and the factor fields in `Network` were removed. A disruption is a scenario folder (`scenarios/<dataset>/<name>/`) with:
   - `template.json`;
   - an edited `optimization_engine.py` (planner's belief);
   - an edited `world.py` (the truth);
   - an optional `data/` copy.
2. **`optimization_engine.py` rewritten with named highspy variables and constraints.** It has three parts:
   - section 1: one parameter function per input, per period;
   - section 2: an extra-constraint hook;
   - section 3: the model.

   Its solutions are identical to the old matrix LP; this was checked on all three datasets.
3. **New `world.py`:** the real world's parameters, the supplier confirmation rule and one-off event processes. `simulation.py` reads all truth from it, so capacities, lead times, demand, prices and route closures can all change by period.
4. **New `check.py` / `twin.cli check`:** deterministic gate before the skeptic. It runs:
   - template, allowed-files, compile, import and signature checks;
   - every parameter function evaluated for every ID and period, giving a factual change list (also written to `sim_results.json` as `model_changes`) and a belief-vs-truth list;
   - value checks;
   - a one-run test simulation.

   An infeasible edit is reported with the HiGHS IIS constraint names.
5. **Recovery uses the edited model from `known_from_period`** (default: the disruption start), so a late discovery can be tested.
6. **Results** record `model_version`, the content hashes of the four model files that ran.
7. **The 7 demonstration disruptions were rewritten as scenario folders.** `datasets/*/disruptions/` was removed, and the adapters no longer write templates; the data files are byte-identical. `AGENT_GUIDE.md` is the modeler's contract.
8. **Tests: 28.** They include eight disruptions of shapes the twin has no code for, plus bad-edit and infeasibility checks.

### Decisions made by the user
| Topic | Decision |
|---|---|
| How disruptions enter | the agent changes the code; possible disruptions are not listed in the twin |
| Simulation side | the agent edits a separate world-model file too (the skeptic reviews both) |
| LP form | named model with highspy (same HiGHS solver) |

### Decisions I made (change any of them)
| Topic | Choice |
|---|---|
| Editable surface | parameter functions + `extra_constraints` (engine); parameter functions + `confirm_orders` + `extra_processes` (world). `solve_window` and `simulation.py` are mechanics, not edited for a disruption (edits there show up in `changed_functions`) |
| Scenario files | full copies of the base files (like a branch), not patches |
| Holding cost and penalty | one value per product (no period argument); everything else per period |
| Warehouse capacity in the simulation | not enforced (the LP plans within it); a loss of space is modeled by removing stock in `extra_processes` |
| Time-varying lead time in the simulation | the lead time of the period in which the supplier ships |
| New suppliers / lanes | through an optional `data/` copy in the scenario folder |
| Check outcome | errors block; changes outside the window, belief ≠ truth and unchanged files are warnings for the skeptic |

### Things to keep in mind
- **medium-supplygraph results moved slightly.**
  - Nominal: lost units are unchanged; cost moved by $29 out of $7.7M.
  - Recovery: lost units moved by 0.2% (plant 2115) and 0.01% (plant 2119).
  - This is HiGHS choosing a different solution among plans with the same cost (the model has many ties). Small and Brunel are identical, order for order.
- **medium-supplygraph runs take about 115 s** instead of 70 s, because building named models costs more than the matrix form.
- **The base files are frozen into each scenario** when it is created. After a base change, re-create the scenarios or merge the change into them.
- **Requirement 15 (operations).** The project requirements describe changes "through a documented set of operations". Here, those operations are the editable functions and their rules in `AGENT_GUIDE.md`, not a list of disruption types.
- **git is not initialized yet.** The architecture needs it: base on main, one branch per scenario, commits only by the orchestrator.

## 2026-11-13 (later): medium split into two datasets, Brunel added, supplier confirmation, "do nothing" redefined

### What was done
1. **Renamed** `medium` → `medium-supplygraph` (folder, adapter output, tests, docs, results). "Medium" is now a difficulty level with two datasets.
2. **Added `medium-brunel`** (`adapters/brunel.py`): the Brunel logistics dataset converted to the same format. Assumptions: `datasets/medium-brunel/ASSUMPTIONS.md`.
3. **Fixed a model–simulation mismatch on shared capacity.** The simulation gave each product node of a plant the plant's whole shared capacity, so a planner that did not know the real capacity could be over-delivered. Now **suppliers confirm each period's orders up to their real capacity** (per product and shared: exactly the LP's limits) and refuse the rest (`simulation.confirm_orders`; refused units are reported as `refused_units_mean`). This replaces the earlier behavior where excess orders queued at the supplier.
4. **"Do nothing" redefined** (user decision): it replays the nominal scenario's orders of the same run and never reacts. With refusals visible, the previous "do nothing" (a rolling planner unaware of the disruption) recovered on its own, which made it a hidden recovery.
5. **Tests**: 17 (added: suppliers confirm at most real capacity; Brunel dataset loads). All datasets re-run; README results updated.

### Decisions made by the user (Brunel)
| Topic | Decision |
|---|---|
| Unit | 1 unit = 1 order (Brunel capacity is in orders per day) |
| Products | 20 product families (orders grouped by allowed plants, VMI rules included) |
| Demand points | the 9 largest customers + "all other customers", all at PORT09 |
| Demand | snapshot orders scaled so the PLANT03-only family uses 85% of PLANT03 (1,155 orders/day in total) |
| Demand variability | sd = sqrt(mean) (Poisson-like) |
| Do nothing | replay the nominal plan, no reaction |

### Decisions I made (Brunel; change any of them)
| Topic | Choice |
|---|---|
| Price per order | plant's warehouse cost per unit × family's average units per order |
| Freight and lead time | cheapest carrier option from the plant's port to PORT09, valued at all real order weights; lead = its transit days (at least 1) |
| PLANT16 | at the destination port (historical customer pickups): freight $0, lead 1 day |
| Holding, penalty, starting stock | same rules as medium-supplygraph (25%/year of order value; 3× order value; 7 days) |
| Lookahead | 21 days (PLANT02's cheapest lane takes 14 days) |
| Disruptions | PLANT03 −30% days 14–34; PLANT02 outage days 14–27 |

### Things to keep in mind
- **Brunel has little supplier choice**: about 75% of orders can only go to PLANT03, so its capacity loss cannot be rerouted (do nothing ≈ recovery); the PLANT02 outage is fully recovered by moving volume to PLANT03/PLANT10.
- **medium-supplygraph now shows almost no recovery gain**, because there is no spare capacity at other plants (capacity = average production). The earlier gap partly came from the queueing behavior that has now been fixed.

## 2026-11-13: first build of the twin (small + medium)

### What was done
1. **Package `digital_twin/`** created next to `rp_supplynetpy_lp/` (kept as a reference). Modules: schema, operations, optimization engine, rolling planner, demand, SupplyNetPy simulation, scenarios, metrics, figure, command line (see README).
2. **Small dataset** (`adapters/generated.py`): the earlier generated small example extended to 2 products, 3 suppliers, 2 warehouses, shared supplier caps, 12 weekly periods, 3 disruption templates. Assumptions: `datasets/small/ASSUMPTIONS.md`.
3. **Medium dataset** (`adapters/supplygraph.py`): SupplyGraph transformed to 40 products, 25 plants, 13 storage locations, 2,755 routes, 56 daily periods, 2 disruption templates. Assumptions: `datasets/medium-supplygraph/ASSUMPTIONS.md`.
4. **Runs**: all five disruptions run (small 50 runs, medium 10 runs); results and figures in `outputs/`.
5. **Tests**: 15 tests (data checks, operations, LP capacities, recovery beats do nothing, repeatability, independence from worker count). Full command-line runs give byte-identical `sim_results.json`.

### Decisions made by the user
| Topic | Decision |
|---|---|
| Base data | SupplyGraph for medium; generated data (the earlier example's logic) for small |
| Demand | one real day as the mean: **30 Mar 2023**, randomized each period |
| Demand variability | each product's historical standard deviation (normal, cut off at zero) |
| Shortages | lost sales, at every level |
| Capacity structure | optional cap per supplier–product **and** optional total per supplier |
| Capacity value (medium) | product's average daily production split evenly across its plants (no headroom) |
| Warehouses | 2 in small; the 13 storage locations in medium; no transfers until the hard level |
| Demand split (medium) | by the number of the product's plants feeding each storage location |
| Lanes (medium) | any plant → any storage location; recorded link cheapest and fastest, others generated |
| Prices, lead times | generated, everything recorded in an `.md` |
| Re-planning | every period (rolling) |
| Simulator | SupplyNetPy |
| Disruptions | plant (supplier) capacity loss only for now |
| Horizon (medium) | 8 weeks (56 days), 2-week (14-day) lookahead |

### Decisions I made (defaults; change any of them)
| Topic | Choice | Where |
|---|---|---|
| Small size | 2 products (B made only by Vietnam and Mexico), 60/40 demand split, shared caps S1 80 and S3 70 per week | `adapters/generated.py` |
| Small variability | sd = 10% of mean | same |
| Planning buffer | planner plans for mean + 1.0 × sd (`planning_safety_factor`) | both `params.json` |
| Medium starting stock | 7 days of mean demand | `adapters/supplygraph.py` |
| Medium prices etc. | base price $1–5, supplier price ×0.95–1.10, holding 25%/year, penalty 3× price, recorded-lane lead 1–2 days, other lanes +1–3 days, transport $0.03 (+$0.03 per extra day) | same, seed 2026 |
| Medium runs | 10 per scenario (50 for small) | `params.json` |
| Products sold but never produced | SO0001L12P, SO0002L09P, SO0005L04P (15 units on the base day) left out of demand: capacity is zero under the rule | `ASSUMPTIONS.md` |
| Demand correlation | one shock per product per period shared by all its warehouses (keeps the product's sd) | `twin/demand.py` |
| Period numbering | periods start at 0; templates say so | templates |
| Code location | `final_project/digital_twin/` | |

### Problems found and fixed during the build
| Problem | Fix |
|---|---|
| SupplyNetPy's demand node rejects zero-unit orders | zero draws are floored at 1e-6 units |
| SupplyNetPy calls arrival/quantity functions once at construction | both are written as functions of the clock (no hidden state) |
| Lost customer orders are not in `demand_received` | demand = received + lost (as in the earlier example) |
| Arrivals and planning at the same timestamp had no defined order | lead times shortened by 0.02 days; planner runs at +0.01 days |
| **Simulation and model disagreed on capacity loss**: the supplier's store still held a full period of output when the loss started, so the unaware planner collected units the aware planner believed did not exist (recovery looked worse than doing nothing for the Mexico outage) | at the start of each disrupted period, stock above capacity × factor is removed (`Inventory.destroy`), so the supplier ships at most what the planner assumes |
| Medium runs took 21 s each | runs execute in parallel worker processes (spawn); results are identical for any worker count |
| Runtime in `sim_results.json` broke byte-identical repeats | runtime is printed only |

### Things to keep in mind
- **Medium has little spare capacity.** Capacity equals average production, so total capacity is 1.05× base-day demand and several products are short even without a disruption (nominal fill 90.6%). Re-planning therefore recovers only part of a plant's loss. Adding headroom (for example 15%) would show recovery more clearly; it would be a new decision.
- **Products with no sales on the base day (10 of 40) have no demand** in the twin.
- **Recovery can cost less than nominal** (small Taiwan case): the planner buys less from the disrupted supplier and holds slightly less stock; lost units are nearly the same.
- **Do nothing keeps losing after the disruption ends** (small Taiwan case): the unaware planner keeps ordering full volumes, orders queue at the disrupted supplier, and the queue takes weeks to clear.

### Next steps (not built)
SQLite store and agent interface, more disruption types, warehouse transfers, hard level, possibly capacity headroom for medium.
