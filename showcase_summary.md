# 1. Title

Disruption War Room: Agents That Re-Plan Supply Chains

Describe a supply disruption in plain words; get a recovery plan that was optimized and tested in simulation.

Ibrahim Cetinkaya, Mohammed Rady, Jackson Bauer, ADS 5984 Agentic AI in Practice, Virginia Tech.

# 2. The problem

Our user is a supply chain manager who knows the suppliers and customers but cannot code or build models. When a supplier or port fails, they decide from experience, fast but untested, or wait days for analysts to rerun the models. Our system lets them type the disruption in plain language, confirm how it was understood, modify the decision engine in the digital twin, and get a recovery plan with lost demand and cost compared with doing nothing, traceable to the model and simulation behind it.

# 3. Agent personas

1. Modeler agent. Role: turns a disruption report into a confirmed template, then into code edits of the model. Inputs: the user's report and answers, a dataset summary, the editable model functions. Outputs: clarifying questions or a confirmation text, then a draft with an edited planning model and simulation world, a diff, and a status. Tools: an LLM, the dataset files, the twin's check command. Hands work to the Skeptic; today the user starts the simulation.
2. Skeptic agent. Role: independently approves or rejects the Modeler's draft. Inputs: template, diff and the check's facts, never the Modeler's reasoning. Outputs: approval or objections, sent back to the Modeler. Runs on a different LLM from the Modeler.
3. Interpreter agent. Role: explains results in plain language. Inputs: sim_results.json, the disruption description, base and modified models. Outputs: which suppliers take over, remaining lost demand, cost change, and follow-up answers, reviewed by a separate auditor (planned).
4. Orchestrator. Role: a deterministic LangGraph graph (not an LLM) that runs hand-offs, round limits, commits and simulation runs. Today the Streamlit interface does these steps.

# 4. Knowledge stores and tools

1. Company dataset files: products, suppliers, capacities, lanes, demand; used by the Modeler and the twin. Everything that lives in an ERP is transmitted to a digital twin.
2. Digital twin: composed of the simulation and the optimization engine. Optimization engine: a linear program solved that chooses order quantities over a rolling window. Simulation: SupplyNetPy plays the plan out day by day with random demand and closes the loop for the digital twin.
3. Working folder: drafts, templates, Modeler reasoning logs, LLM call logs, and sim_results.json (results plus hashes of the model files used).
4. Virginia Tech ARC LLM API: hosted language models; the Modeler uses one, the Skeptic will use another.
6. Check command: evaluates every edited parameter for every supplier and period, listing exactly what changed.
7. LangGraph: connects agents, checks and simulation as graph nodes, with conditional edges for loops and an interrupt for human approval.
No vector store, graph database or MCP server is used.

# 5. How the agents interact

A centralized sequential pipeline with review loops, to be assembled in LangGraph:
1. The user sends a report to the Modeler through the interface.
2. The Modeler returns questions or a confirmation; the user answers or approves.
3. The Modeler drafts edits; deterministic checks run.
4. The Skeptic approves or returns objections to the Modeler (planned).
5. The orchestrator commits the scenario and runs the twin (planned; the user triggers the run today).
6. The Interpreter explains results to the user in plain language, with every number cited to a deterministic fact from sim_results.json.

# 6. The agentic loops

1. Trigger: the user submits a disruption description.
2. Clarify loop: code keeps a value only if it is quoted from the user's words and every ID exists in the data; otherwise the user gets a question. At most four rounds.
3. Human approval: a pop-up shows confirmation text written by code; the user approves or corrects.
4. Repair loop: guards reject invented IDs, imports and file access; the check compiles the edit, evaluates every parameter and runs a test simulation. Errors go into a fresh prompt, up to four attempts.
5. Review loop (planned): Skeptic objections trigger another round, up to a round limit; open objections go to the user.
6. Termination: a draft passes, the cap is reached, or the model is reported infeasible.
7. Simulation: nominal, do-nothing and re-planned scenarios, with identical random demand.

# 7. Guardrails

Grounding: values must be quoted from the user and IDs must exist; the human approves before anything changes. Safety: only listed functions can change, relaxing constraints is blocked, and infeasible models are reported, never loosened. Reliability: prompts are rebuilt each round, and results are reproducible and record model versions.

# 8. Why multi-agent

Turning free-form disruptions into model changes needs judgment a script cannot provide, yet an LLM grading its own edits tends to approve them. An independent Skeptic, with deterministic checks in between, catches errors the Modeler misses, while the solver and simulation keep the numbers exact.

# 9. Example run

1. On the Brunel dataset the user types: "PLANT03 is completely shut down for all of its products from day 15 to day 28, counting days from 1."
2. In about 90 seconds the Modeler shows: PLANT03, all products, 100% loss, periods 14 to 27. The user approves.
3. In about 20 seconds it sets PLANT03's capacity to zero in that window; all checks pass.
4. The simulation takes about 10 seconds: 99.8% of demand served normally, 81.2% if nothing changes, 81.6% re-planned; about 75% of demand can only be made at PLANT03.
