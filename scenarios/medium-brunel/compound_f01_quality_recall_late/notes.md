# F01 quality recall, discovered late (compound, with late discovery)
- **Components:** a one-off event (half of the F01 stock at all ten customer points destroyed at the start of
  period 10) and a product-specific capacity cap (PLANT03/F01 at 506.5 orders/day, periods 10-19).
- **Why compound:** a stock loss and a capacity loss on the same product, and the planner finds out late.
- **What it tests:** `extra_processes` (stock destroyed in the simulation), a product-specific limit on an offer
  that has no own capacity in the data (only the plant total), and `known_from_period` 13: until then even the
  re-planned scenario orders as normal and PLANT03 refuses the excess. The check warns that the world changes
  before the planner knows, which is intended here.
- The planner's edit has only the capacity cap: it sees the destroyed stock through the inventory it observes.
