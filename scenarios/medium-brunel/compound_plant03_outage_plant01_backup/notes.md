# PLANT03 outage with PLANT01 backup (compound, with a recovery option)
- **Components:** PLANT03 capacity 0 in periods 14-27; a new offer PLANT01/F01 (price 2,521.19 = 1.25 x PLANT03's,
  capacity 400/day) added in `data/supplier_products.csv`, usable from period 17 (qualification takes 3 days).
- **Why compound:** an outage plus a structural change to the network (a new supplier-product pair).
- **What it tests:** the optional `data/` copy (new offer, `absent -> value` in the check), an offer that exists
  but is unusable before a date, and how much of the plain PLANT03 outage (81.6% fill re-planned) a backup
  line recovers. PLANT01 is the largest plant in the data (1,070/day) and almost idle in the nominal run.
- The do-nothing plan never uses PLANT01 (it was made without the offer); the re-planned one can, from period 17.
