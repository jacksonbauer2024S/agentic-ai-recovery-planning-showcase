# Peak season with freight crunch (compound, network-wide)
- **Components:** demand x1.25 (sd x sqrt(1.25)) for every family and customer, freight x1.4 on every lane, and
  PLANT02's lead time 14 -> 20 days, all in periods 21-41.
- **Why compound:** a demand shock and two logistics shocks at once, none tied to a single supplier.
- **What it tests:** network-wide edits (thousands of changed parameter values; the check summarizes them),
  PLANT03 running above capacity (F01 861 x 1.25 = 1,076 > 1,013), and a lead time close to the lookahead
  (20 < 21: an order placed on day k still arrives inside the window only in its first period).
- Announced at the start (known_from_period 21), so the planner cannot pre-build.
