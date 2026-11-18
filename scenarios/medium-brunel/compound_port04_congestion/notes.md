# PORT04 congestion (compound)
- **Components:** lead time +5 days and freight x1.5 on every lane of the seven PORT04 plants, periods 14-27.
- **Why compound:** one location event hits several suppliers at once, through two different parameters.
- **What it tests:** time-varying lead times (the simulation uses the lead time of the shipping period),
  lead times near the lookahead (3 + 5 = 8 < 21), and rerouting to plants at other ports (PLANT02/10 for F02/F05,
  PLANT04 for F03, PLANT05 for F06).
- Planner and world get the same edit (the planner is told at the start, period 14).
