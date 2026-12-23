# Open lanes and honeycombing in single-lot deep-lane storage

Code and anonymised summary tables for the article "How many lanes does a lot hold open? Measuring honeycombing in single-lot deep-lane storage from operating data" (Dat Lam Quoc, manuscript under submission).

When each lane of a deep-lane store may hold one lot only, the empty positions of a part-filled lane cannot be used by other lots. The article measures how many lanes a lot holds open, how many positions it traps, and how well this can be predicted. This repository holds the trip model, a generator of synthetic stores, a script that builds trips from a mission log, the summary tables behind the article, and a script that redraws its figures.

## What is not included, and what was changed
- **The raw data are not included.** The stock lists and mission logs belong to a company. Tables per lot are not included either.
- **The tables are anonymised and rounded.** The size of the store is given only as about 43,000 positions in about 2,300 lanes. Calendar dates are replaced by relative days: day 1 is the opening day of the data. Months are numbered from month 1. Values are rounded to three to five digits. All analyses were run on the exact values.
- **The files written before the analyses are not posted.** `PREREG_HASHES.md` lists their SHA-256 hashes; the full versions can be provided to the editor on request.

| Period | Days |
|---|---|
| Development period | 1 to 134 |
| Mission log 1 | 23 |
| Mission log 2 | 122 to 133 |
| Test window A | 139 to 152 |
| Test window B | 178 to 201 |

## Scope and limits
- The model was tested once on later data of **one** warehouse. It is meant for lots that arrive in trips from a production line. For other lots it was inaccurate (total error +44 %).
- The pooled test passed narrowly: window A alone failed the second criterion, 6 of 8 size bins passed where 6 were needed, and about two thirds of the bootstrap samples passed.
- Three earlier models failed.
- Everything named `p3a_*`, `p4_*` and `p5_*` is **exploratory**: it was computed after the test data had been opened. Simple predictors that know lot size and source do as well as the model or better (`results/p3a_B3_comparators.csv`).
- Everything named `p1c_*` and `pg2_*` is **simulation**. It is not evidence from other warehouses.

## Contents
| Path | What it is |
|---|---|
| `src/make_figures.py` | redraws the figures from the tables in `results/` |
| `src/pn_model.py`, `results/pn_params.json` | the locked trip model and its five parameters (unchanged; hashes in `PREREG_HASHES.md`) |
| `src/p1c_model.py` | the same model with free number of blocks, tiers and lane depth; `python p1c_model.py` checks that it equals the locked model draw by draw |
| `src/p4_props.py`, `results/p4_prop_*.csv`, `results/p4_scalefree*.csv` | numerical check of the three propositions, and the scale-free profile |
| `src/p1c_grid.py`, `results/p1c_grid.csv` | grid of synthetic stores: depth, trip size, tiers, blocks, lot sizes |
| `src/pg2_grid.py`, `src/pgmodel.py` | synthetic store with retrieval and finite lanes (earlier model version) |
| `src/krule.py` | the earliest model, which failed; kept as a comparator |
| `src/build_trips.py` | trips and the parameters s, m, p from a mission log; `--demo` runs on a synthetic log |
| `src/export_open_data.ps1`, `src/p1c_open.py`, `src/p1c_verify.py` | the model on the open lot stream of Sirri et al. (doi 10.5281/zenodo.18229759, CC BY 4.0; not copied here), and a check of the simulator |
| `results/table2_*` to `table6_*` | trips in the two logs, open lanes and errors by size, quantities and sources of trapped positions by period |
| `results/pn_*` | cross-validation and out-of-sample test |
| `results/p3a_*`, `p4_*`, `p5_*` | exploratory checks, profile by lot size and source, look-up table of the planning aid with its worked example |

In column names, `rule` means the trip model, `S0 locked K` the fixed number of open lanes by size group, and `P0 rule` the earliest model.

## Run
Python 3.11 or later.

```
pip install -r requirements.txt
cd src
python make_figures.py          # figures from the summary tables, written to ../figures (seconds)
python p1c_model.py             # self-test of the model
python build_trips.py --demo
python p4_props.py              # about 1.5 minutes
python p1c_grid.py              # about 3 minutes
```

`make_figures.py` draws every data figure of the article and its supplement except Figure 7, which plots single lots. The scripts behind the `p3a_*`, `p5_*` and most `p4_*` tables read the raw data and are not included. Some scripts overwrite their table in `results/`.

## Licence
Code: MIT (`LICENSE`). Summary tables in `results/`: CC BY 4.0 (`LICENSE-DATA`). To cite, see `CITATION.cff`.
