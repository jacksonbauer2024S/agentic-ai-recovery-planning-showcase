# Modeler guide: turning a confirmed disruption into code

This is the contract between the twin and the modeler agent, and the reference the skeptic reviews against. A disruption can take any shape: the twin has no list of disruption types. The modeler expresses a disruption by **editing copies of two files** in a scenario folder. Deterministic code then checks the edit (`check`), and the twin runs it (`run`).

## The workflow

```
1. agent asks for the disruption; user confirms        -> template.json
2. python -m twin.cli new --dataset datasets/<d> --name <scenario>
                                                     -> scenarios/<d>/<scenario>/ (copies of the base files)
3. modeler edits optimization_engine.py and world.py (and data/ if needed)
4. python -m twin.cli check --dataset datasets/<d> --scenario scenarios/<d>/<scenario>
                                                     -> check_report.json (errors block; warnings for the skeptic)
5. skeptic reviews: template + base files + diff + check_report.json (not the modeler's reasoning)
6. python -m twin.cli run --dataset datasets/<d> --scenario scenarios/<d>/<scenario>
                                                     -> sim_results.json + twin_results.png
7. the interpreter (`agents/interpreter.py`) explains sim_results.json in plain language, citing deterministic facts
```

## The two files

| File | Says | Used by |
|---|---|---|
| `optimization_engine.py` | what the **planner believes** once it knows of the disruption | the recovery planner, from `known_from_period` |
| `world.py` | what is **really true** with the disruption | the simulation, in the do-nothing and recovery scenarios |

The nominal scenario always uses the base copies in `twin/`, which are never edited for a disruption.

**Usually both files get the same edit**, written with `k` in the engine and `t` in the world. They differ on purpose only when the planner's knowledge is wrong or incomplete, for example:
- a supplier claims 30% loss but really lost 50%;
- a fire the planner is never told about.

The check lists every disagreement under `belief_vs_truth`.

## What to edit

| Disruption (examples) | `optimization_engine.py` | `world.py` |
|---|---|---|
| capacity loss, outage, strike at a supplier | `offer_capacity`, `supplier_capacity` | same |
| shipping delay, port congestion | `lead_time` | same |
| lane, port or border closed | `route_available` | `route_open` |
| price shock, tariff, freight surge | `unit_price`, `transport_cost` | same |
| demand surge or drop | `demand_forecast` | `demand_mean` (and `demand_sd`) |
| warehouse losing space | `warehouse_capacity` | remove stock in `extra_processes` |
| fire, theft, spoilage (stock destroyed once) | usually nothing (the planner sees the stock fall) | `extra_processes` |
| supplier allocates differently (e.g. favours other buyers) | `offer_capacity` as believed | `confirm_orders` |
| policy or rule (e.g. at most 30% from one region, dual sourcing) | `extra_constraints` | nothing |
| new emergency supplier or lane | `data/` copy with the new rows (+ its limits in the functions) | same `data/` |

### Parameter functions (section 1 of both files)

- **Arguments:** each takes `net` (the dataset) plus IDs and a period, and returns the value for that period.
- **Periods** are numbered from 0. The window is `start_period`..`end_period` in the template.
- **Capacities:** `None` means no limit.
- **Lead times:** whole numbers, at least 1.
- **Routes:** `route_available` and `route_open` return `True` or `False`.
- **Safe pattern:** read the base value, change it only for the affected IDs and periods, and return the base value otherwise:

```python
def offer_capacity(net, s, p, k):
    cap = net.offers[(s, p)]["capacity"]
    # DISRUPTION EDIT: Taiwan (S2) loses 50% of its capacity in periods 3-8
    if cap is not None and s == "S2" and 3 <= k <= 8:
        return cap * (1 - 50 / 100)
    return cap
```

### Constraints that are not parameters (`extra_constraints`, engine only)

`x[(s,p,w,k)]`, `I[(w,p,k)]` and `u[(w,p,k)]` are highspy variables. An `x` key exists only where an order arrives inside the window, so filter with `x.items()`. Name every constraint:

```python
def extra_constraints(h, x, I, u, net, K):
    for k in K:
        vs = [v for (s, p, w, kk), v in x.items() if s == "S2" and kk == k]
        if vs:
            h.addConstr(sum(vs) <= 20, name=f"s2_limit[{k}]")
```

### One-off events (`extra_processes`, world only)

`ctx` holds `env` (clock in days), `L` (days per period), `H`, `net`, `nodes` (`"s:p"` and `"w:p"`) and `links` (`"s:p>w"`). Wait until the event time, then act:

```python
def extra_processes(ctx):
    env, L = ctx["env"], ctx["L"]
    def fire():
        yield env.timeout(5 * L - env.now)          # start of period 5
        node = ctx["nodes"]["W1:P1"]
        node.inventory.destroy(node.inventory.level, reason="fire")
    env.process(fire())
```

### New rows (`data/`)

Copy the whole dataset folder to `scenarios/<d>/<scenario>/data/` and add rows: a supplier in `suppliers.csv`, its offers in `supplier_products.csv`, its lanes in `lanes.csv`.
- Keep `horizon_periods` unchanged.
- The real world and the informed planner use the copy; the nominal planner never sees it.
- The check lists new keys as `absent -> value`.

## Rules

1. **Change only what the confirmed template says.** Use only IDs that exist in the dataset or in `data/`. Never guess a missing value: ask through the orchestrator.
2. **Keep every function name and its parameters.** Bodies may change, and new helper functions may be added.
3. **Do not relax the model to make it feasible.**
   - Lost sales already keep the base model feasible.
   - If your constraints make it infeasible, the check fails with `InfeasibleModel` and the names of the conflicting constraints.
   - Report that; do not loosen limits the user did not ask to loosen.
4. **Section 3 of the engine (`solve_window`) and the simulation mechanics (`twin/simulation.py`) are not edited for a disruption.** If a disruption truly cannot be expressed through sections 1 and 2 of the two files, say so: it is a change to the base model and needs developer review. Edits there show up under `changed_functions`.
5. **Mark each edit** with a `# DISRUPTION EDIT: ...` comment that restates the template line it implements.
6. **The folder may contain only** `template.json`, `optimization_engine.py`, `world.py`, `data/` and `notes.md`.

## template.json

```json
{
  "disruption_name": "Taiwan capacity loss",
  "description": "Supplier B (Taiwan) loses 50% of its capacity in periods 3-8.",
  "start_period": 3,
  "end_period": 8,
  "known_from_period": 3,
  "details": {"anything confirmed with the user": "free form"}
}
```

- **Required:** `disruption_name`, `description`, `start_period` and `end_period`.
- **`known_from_period`** is when the planner learns of the disruption; the default is `start_period`. Set it later to test a disruption that is discovered late.
- **`details`** is free form and not interpreted by the twin.

## What the check guarantees

`python -m twin.cli check` returns `ok: false` with errors when:
- the template is incomplete or outside the horizon;
- the folder holds a file that isn't allowed;
- a file doesn't compile or import;
- a function is missing or its parameters changed;
- the `data/` copy fails the dataset checks;
- a parameter returns an error, a negative value, a lead time that isn't a whole number of at least 1, or a route flag that isn't `True` or `False`;
- nothing was changed;
- the one-run test simulation fails (including an infeasible LP).

It warns, for the skeptic to judge, when:
- a file is unchanged;
- changes fall outside the disruption window;
- the world changes before the planner knows;
- belief and truth differ;
- a lead time reaches the lookahead.

Its `changes` section is the factual record of the edit. Every parameter is evaluated for every ID and period, for example:

```
offer_capacity[S2,P1] periods 3-8: 80 -> 40
```

The same section is written into `sim_results.json` under `model_changes`, next to `model_version` (content hashes of the four files that ran).

## Keeping scenarios in step with the base

A scenario folder holds full copies of the base files at the time `new` ran. If the base model changes later, older scenarios keep the old code, and `changed_functions` will show it. Under version control, a scenario is a branch from the base. Re-create the scenario, or merge the base changes, before comparing results across base versions.
