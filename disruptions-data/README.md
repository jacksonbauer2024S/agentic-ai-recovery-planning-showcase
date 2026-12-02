# disruptions-data

Example disruption entries in the format of [`../disruption_types.yaml`](../disruption_types.yaml) (spec 2.0). Each entry is a plain-language report together with the model edit that expresses it (the ground truth), the twin's check report, and the results of 10 seeded simulations.

So far there are 15 entries for `medium-supplygraph`, one per class. Class 10.2 (new lane) is left out: every SupplyGraph plant already has a lane to every storage location, so there is no new lane to add.

## Layout

```
disruptions-data/
  build_supplygraph.py                 rebuilds everything below (edits are defined in ENTRIES)
  index_medium-supplygraph.json        one line per entry: classes, window, outcome, mean fill and cost
  medium-supplygraph/
    medium-supplygraph-0001_<slug>/
      entry.json                       the dataset entry (dataset_entry_schema in the spec)
      check_report.json                python -m twin.cli check output, including its one-run test
      simulation_traces.json           per seed and mode: demand and lost units per period
      model/                           a valid twin scenario folder
        template.json
        optimization_engine.py         edited planner model (what the planner believes)
        world.py                       edited world (what is true in the simulation)
        data/                          only for 10.x: dataset copy with the new rows
```

The model files sit in `model/` because the twin only accepts template, model and data files in a scenario folder. To re-run one entry with the twin's CLI:

```
python -m twin.cli run --dataset datasets/medium-supplygraph --scenario disruptions-data/medium-supplygraph/<entry>/model
```

To rebuild every entry (about 18 minutes on 32 cores):

```
python disruptions-data/build_supplygraph.py
```

## How the entries were made

- **Edits.** Each edit is written the way the modeler agent writes one (`AGENT_GUIDE.md`): the parameter functions are changed for the confirmed IDs and periods only, with a `# DISRUPTION EDIT:` comment. Class 9 changes `extra_constraints` in the planner file only. Class 10 also adds rows in `data/`. There are no fixed operations.
- **`expected_changes`.** The complete list of change lines from the twin's `parameter_changes` (the check report truncates long lists at 200 lines). An agent's edit is correct when its check report lists exactly these lines.
- **Simulation.** Each seed is one run of the twin's three modes, using the spec's seeds (11, 23, …, 101) and common random numbers:
  - `baseline`: nominal world, base planner.
  - `do_nothing`: disrupted world, with the baseline orders replayed.
  - `recovery`: disrupted world, with the edited planner from `known_from_period` (= `start_period`).
- **LP reference.** One LP solve over the whole horizon from period 0, on the planner's forecast (mean + 1 sd):
  - `baseline`: base model.
  - `do_nothing`: the disrupted model with the whole baseline plan fixed. It is infeasible when the baseline plan breaks a disrupted limit.
  - `recovery`: the disrupted model with the baseline orders fixed before `start_period`.

  The fill rate is measured against the forecast, so it is far below the simulated fill rate in SupplyGraph: baseline 57% here, vs 93% in the simulation.

## Metric definitions (per seed, per mode)

Each metric is compared with the baseline of the same seed. In SupplyGraph, one period is one day.

| Field | Definition |
|---|---|
| `cost` | purchase + holding + lost-sale penalty |
| `fill_rate` | 1 − lost units / demand units |
| `lost_units` | demand not served over the horizon |
| `products_stocked_out` | products with any lost demand |
| `days_below_baseline_fill` | periods whose fill rate is more than 0.1 point below the baseline's |
| `resilience_loss_area` | sum over periods of max(0, baseline fill − fill) |
| `time_to_recover` | periods from `start_period` to the first period after the last one below the baseline; `null` if still below in the last period; `0` if never below |

`summary` gives the mean, std (ddof = 1), p05 and p95 over the 10 seeds.

## Outcome labels

The outcome labels follow the spec's rules, applied to the simulation means, with cost used as the objective. One interpretation was needed: for `fully_recoverable`, "do nothing is worse" is read as a lower fill rate **or** a cost more than 0.1% higher.

| Entry | Class | Outcome |
|---|---|---|
| 0001 Plant 2111 capacity −50% | 1.1 | unrecoverable |
| 0002 Plant 2120 fire, 5 days | 1.2 | unrecoverable |
| 0003 Plant 2115 SOS001L12P line stop | 1.3 | unrecoverable |
| 0004 Plant 2117 escalating strike | 1.4 | unrecoverable |
| 0005 Plant 2103 monsoon delay +3 | 3.1 | no_recovery_needed |
| 0006 SL1130 dock congestion +2 | 3.2 | unrecoverable |
| 0007 PL2103 → SL330 lane closed | 4.1 | partly_recoverable |
| 0008 19xx network flooded, 6 days | 4.2 | fully_recoverable |
| 0009 21xx energy surcharge +25% | 5.1 | unrecoverable |
| 0010 Heatwave, S group +50% | 6.1 | partly_recoverable |
| 0011 PL2103 sourcing cap 1,000/day | 9.1 | no_recovery_needed |
| 0012 Dual sourcing ≤ 50% per plant | 9.2 | no_recovery_needed |
| 0013 Daily purchasing budget 85,000 | 9.3 | no_recovery_needed |
| 0014 Emergency supplier PL9001 | 10.1 | no_recovery_needed |
| 0015 PL1903 qualified for SOS001L12P | 10.3 | no_recovery_needed |

## Known limitations

- **Class 9 and 10 labels.** These classes change only the planner, or add an option that `do_nothing` never uses. So `do_nothing` equals the baseline and the spec's rules always give `no_recovery_needed`. For class 9, `recovery` is the cost of complying with the rule. For class 10, it is the gain from the new option.
- **`unrecoverable` in SupplyGraph.** The baseline already loses demand, so the spec's "lost demand > 0" test always holds. "Unrecoverable" here means re-planning does not beat do nothing by more than 0.1%. SupplyGraph has almost no spare capacity (1.05 times demand), so the lost output cannot be replaced.
- **Noisy period-level metrics.** `days_below_baseline_fill` and `time_to_recover` use a 0.1-point tolerance on daily fill rates. After a disruption, the recovery run's stock differs from the baseline's, so small daily differences keep counting as "below". Read these two together with `resilience_loss_area`.
