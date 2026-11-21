# Raw source data

The adapters in `adapters/` turn these files into the twin's datasets in `datasets/` (the built datasets are committed too, so the twin runs without rebuilding them).

| Folder | Used by | Source |
|---|---|---|
| `generated/small` | `adapters/generated.py` → `datasets/small` | generated for this project by `generate_dataset.py` (`generated/medium` is an earlier, unused variant) |
| `SupplyGraph/` | `adapters/supplygraph.py` → `datasets/medium-supplygraph` | copy of github.com/CIOL-SUST/SupplyGraph at commit 0e6d010 (Wasi, Islam and Akib, arXiv 2401.15299), LGPL-2.1, see `SupplyGraph/LICENSE`. The original `.git` folder is not included. `figures/` was added by us (`visualize_supplygraph.py`). |
| `Brunel/` | `adapters/brunel.py` → `datasets/medium-brunel` | the Brunel supply chain logistics problem dataset (`brunel-data.xlsx`, described in `description.md`). The figures were added by us (`visualize_brunel.py`). |

Rebuild everything from the repository root:

```bash
python -m adapters.generated && python -m adapters.supplygraph && python -m adapters.brunel
```
