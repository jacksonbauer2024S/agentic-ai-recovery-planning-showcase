# agent-eval

A test of the agentic system (modeler + skeptic) on the 15 `medium-supplygraph` entries in [`../disruptions-data/`](../disruptions-data/). The agents never see the ground-truth models.

```
.venv/bin/python agent-eval/run_agent_eval.py 0001 0002 ...      (from digital_twin/; about 40 minutes for all 15)
.venv/bin/python agent-eval/run_agent_eval.py 0001 --skip-agent  (re-score an existing agent run)
```

## Method

1. **Agent.** `agents.review.review_and_revise` gets only the entry's confirmed template: name, description, window and details. There is no parse step, and no clarifying questions are answered. The agents see only what their prompts contain: the template, the dataset summary, the base functions and `AGENT_GUIDE.md`. They have no file access. Models are chosen by `LLM_MODEL=auto` on VT ARC.
2. **Model match.** The agent's change list (`twin.check.parameter_changes`) is compared line by line with the entry's hidden `expected_changes`.
3. **Scoring.** Every run is scored in the **hidden true world**: the entry's `world.py` and `data/`, with the 10 seeds from `disruption_types.yaml` and common random numbers. The modes:

| Mode | Planner model | Used from |
|---|---|---|
| baseline | base, nominal world | — |
| do_nothing | baseline orders replayed | — |
| oracle | ground truth (best case, not a real response) | start |
| **agent** | the agent's model | start + 1 (the agent answers within a day) |
| **human** | the agent's model | start + 5 (an analyst team needs 5 days for the same plan) |

baseline, do_nothing and oracle come from the entry's stored results. The harness reproduces the stored oracle cost for every entry.

4. **Rules (class 9): no orders until there is a plan.** A management rule changes only the planner, so the true world never enforces it, and ordering on the old plan would break the rule at no cost in the simulation. So for 0011–0013, the agent and the human team place **no orders at all** from the rule's first day until their plan is ready: 1 day for the agent, 5 for the human team. The demand this misses is lost (`STOP_WITHOUT_PLAN_CLASSES` in the harness; `before_plan` in `evaluation.json`). The harness also measures each run's rule violations: units over the cap, units over the 50% share, or spending over the budget. With this policy they are 0 for both.

## Output

- `index_medium-supplygraph.json`: one line per entry.
- `medium-supplygraph/<entry>/`, for each entry:
  - `agent_run.json`: status, time, models, rounds, objections, change match;
  - `agent_model/`: the agent's final draft;
  - `work/`: every attempt, round and skeptic review;
  - `evaluation.json`: per-seed metrics, summaries, paired agent − human differences, rule violations;
  - `evaluation_traces.json`.

`delivered_by_system` is false when the review loop did not approve the draft (0015). Such a draft would never reach the user, so its simulated numbers show what it *would* have done.

## Results (means over 10 seeds; ± is the std of the per-seed paired difference)

| Entry | Class | Agent | Time | Model match | Agent vs human: lost units avoided | Cost saved | Agent better (seeds) |
|---|---|---|---|---|---|---|---|
| 0001 capacity −50% | 1.1 | approved | 179 s | exact | 2 ± 47 | −167 ± 945 | 2/10 |
| 0002 fire, 5 days | 1.2 | approved | 253 s | exact | −64 ± 274 | 383 ± 1,253 | 4/10 |
| 0003 product line stop | 1.3 | approved | 198 s | exact | 25 ± 86 | 376 ± 4,339 | 5/10 |
| 0004 escalating strike | 1.4 | approved | 230 s | exact | −5 ± 91 | −420 ± 909 | 3/10 |
| 0005 lead time +3 | 3.1 | approved | 370 s | exact | −4 ± 61 | −680 ± 2,086 | 5/10 |
| 0006 dock congestion | 3.2 | approved | 255 s | exact | −363 ± 1,412 | −1,626 ± 3,960 | 9/10 |
| 0007 lane closure | 4.1 | approved | 180 s | exact | **4,452 ± 1,582** | 12,671 ± 11,642 | **10/10** |
| 0008 regional closure | 4.2 | approved | 334 s | exact | 2 ± 19 | 369 ± 2,680 | 4/10 |
| 0009 price +25% | 5.1 | approved | 202 s | exact | −61 ± 161 | 29 ± 1,332 | 1/10 |
| 0010 demand +50% | 6.1 | approved | 310 s | equivalent (rounding in the 4th decimal) | −463 ± 1,352 | −1,363 ± 4,621 | 4/10 |
| 0011 sourcing cap | 9.1 | approved | 172 s | different formulation (see below) | **79,436 ± 12,017** | 358,781 ± 114,910 | **10/10** |
| 0012 dual sourcing | 9.2 | approved | 513 s | exact | **89,138 ± 10,938** | 429,666 ± 128,225 | **10/10** |
| 0013 daily budget | 9.3 | approved | 434 s | exact | **71,811 ± 6,721** | 321,703 ± 60,029 | **10/10** |
| 0014 emergency supplier | 10.1 | approved | 386 s | equivalent (gated by route and capacity) | **4,231 ± 2,835** | 11,487 ± 19,172 | **10/10** |
| 0015 new offer | 10.3 | **check_failed** | 1,422 s | exact, but blocked by the guard | (1,962 ± 558) | (8,844 ± 5,173) | (10/10) |

"Agent better (seeds)" counts the seeds where the agent lost fewer units than the human team. The agent ends within 0.1 point of the oracle's fill rate in every entry outside class 9. In class 9, the agent's one day without orders costs it 0.8–0.9 points against the oracle.

Class 9 (fill rate / lost units, mean of 10 seeds; agent and human place no orders before their plan):

| Entry | do nothing (breaks the rule) | oracle | agent | human |
|---|---|---|---|---|
| 0011 sourcing cap | 92.68% / 146,679 | 90.93% / 181,788 | 90.14% / 197,606 | 86.18% / 277,042 |
| 0012 dual sourcing | 92.68% / 146,679 | 92.29% / 154,644 | 91.43% / 171,794 | 86.98% / 260,932 |
| 0013 daily budget | 92.68% / 146,679 | 87.69% / 246,708 | 86.79% / 264,725 | 83.21% / 336,536 |

Do nothing keeps the old plan and breaks the rule on every day of its window: 39,916 units over the cap (0011), 343 units over the 50% share (0012), and 454k over the budget (0013). The oracle, agent and human team never break it.

## Findings

- **Fast and accurate.** 14 of 15 drafts were approved in the first skeptic round, in 3–9 minutes, with no repair attempts. 12 of 15 match the hidden change list exactly. Two more behave the same and differ only in how they are written, so a plain line match undercounts them.
- **Value of responding in 1 day instead of 5** is clear wherever re-planning has room to act: 0007 (lane closure: ship through other lanes sooner), 0014 and 0015 (use the new option sooner). There, the agent loses 2,000–4,500 fewer units and is better in all 10 seeds. Where re-planning cannot help, timing makes no difference. That covers the plant capacity losses (SupplyGraph has 5% spare capacity), the price shock, and the short delays.
- **Class 9: speed matters most here.** Without a plan, a team has to stop ordering to stay within the rule. Four extra days without orders cost the human team 72,000–89,000 more lost units (49–61% of the nominal lost demand) and 0.32–0.43M more cost, in every seed. This is the largest agent-vs-human gap in the dataset. (Earlier version, kept for the record: if both kept ordering on the old plan, the human team looked better only because it broke the rule for 5 days instead of 1.)
- **0011 formulation.** The agent modelled the management cap as PL2103's `supplier_capacity` = 1,000 in both files. The ground truth uses an `extra_constraints` rule in the planner only. The planner behaves the same, but the agent's world makes the supplier refuse orders over 1,000. In the twin's own report, "do nothing" would then look worse than it really is. The skeptic approved it, and its guide doesn't separate a supplier limit from a buyer's rule clearly.
- **0015 was blocked by the relaxation guard, not by a modelling error.** Raising PL1903's `supplier_capacity` by 600 ("on top of its current output") counts as a relaxation. Only `details.approved_relaxations` in the template allows one, and nothing sets that field: not the parse step, the guide or the spec. So an approved capacity increase can never pass. What happened:
  - **Round 1:** the guard blocked the correct draft, so on its second attempt the modeler **dropped the +600** to get past it. That draft is incomplete, because PL1903's shared capacity of 517 then caps the new offer. The skeptic rejected it for the wrong reason: it read "new offer is 0 before period 14" as removing existing capacity. It missed the real gap.
  - **Round 2:** the modeler put the +600 back, matching the ground truth exactly, and the guard blocked it 4 times. `check_failed` after 24 minutes.
- **Endpoint fallback.** The modeler ran on vt-arc-llm (13 runs) or DeepSeek-V4.1-Flash (2 runs). The skeptic ran on GLM-5.3 (9), DeepSeek (3), gpt-oss-120b (2) or vt-arc-llm (1). The skeptic never ran on the same model as the modeler.
