# PLANT03 typhoon and demand rebound (compound, sequential)
- **Components:** PLANT03 total capacity -40% in periods 10-20 (1013 -> 607.8 orders/day), then F01 demand +30%
  in periods 21-34 (about 861 -> 1,119 orders/day, more than PLANT03's 1,013, so F01 stays short even after the
  plant recovers).
- **Why compound:** a supply shock followed by a demand shock on the same product.
- **What it tests:** time-varying demand in the world (mean and sd) and in the planner (forecast); whether the
  planner pre-builds stock before the rebound once it knows (from period 10).
- Brunel demand has sd = sqrt(mean), so the sd is scaled by sqrt(1.3) to stay consistent.
