# Open lanes and honeycombing in single-lot deep-lane storage

Code and anonymised summary tables for the article "How many lanes does a lot hold open? Measuring honeycombing in single-lot deep-lane storage from operating data" (Dat Lam Quoc, manuscript under submission).

When each lane of a deep-lane store may hold one lot only, the empty positions of a part-filled lane cannot be used by other lots. The article measures how many lanes a lot holds open, how many positions it traps, and how well this can be predicted. This repository holds the trip model, a generator of synthetic stores, a script that builds trips from a mission log, the summary tables behind the article, and a script that redraws its figures.

## What is not included, and what was changed
- **The raw data are not included.** The stock lists and mission logs belong to a company. Tables per lot are not included either.
- **The tables are anonymised and rounded.** The size of the store is given only as about 43,000 positions in about 2,300 lanes. Calendar dates are replaced by relative days: day 1 is the opening day of the data. Months are numbered from month 1. Values are rounded to at most five decimal places. All analyses were run on the exact values.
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
- Everything named `p8b_*` is **exploratory** too: single lots against the scaling relation, and relocations in window A.
- Everything named `p1c_*`, `pg2_*` and `p8_*` is **simulation**. It is not evidence from other warehouses. In the scenario bank (`p8_*`) the trip model was not better in general: a look-up table carried over better to other layouts where the placement rule caps the open lanes of a lot.

## Scenario bank (simulation)
The tables `p8_*` come from synthetic stores and are **not evidence from other warehouses**. The plan (factors, placement rules, seeds, criteria) and the program were hashed before the run; see `PREREG_HASHES.md`.

| Factor | Levels |
|---|---|
| Lot sizes | sizes from the open data set (`bologna`) and six log-normal streams: median 40, 150 or 500 pallets, sigma of log size 0.5 or 1.0 |
| Layout | 1 to 4 blocks; 3, 6, 9 or 12 tiers; lanes of 5, 10, 20 or 30 positions |
| Placement rule | P1 one open lane per lot; P2 at most 2, 4 or 8 open lanes; P3 nearest part-filled lane in the block; P4 even spread over tiers; P5 the trip model |
| Trip size | 1, 2 or 4 pallets |
| Target fill | 60, 75 or 90 % |
| Mean storage time | 10,000 or 30,000 pallets stored |
| Seeds | 20 per cell |

This gives 56,448 cells (`p8_cells.csv.gz`). The tables with the suffix `_ample` come from a second run with so many lanes that no lot runs short (9,408 cells). That run was added while the main grid was running and before its answers were seen. The other tables answer four questions:

| Tables | Question |
|---|---|
| `p8_plateau*`, `p8_size_profile*` | Are trapped positions nearly independent of lot size for lots above 80 pallets? In most layouts yes, under every rule, so this does not point to one mechanism. |
| `p8_propositions*`, `p8_growth*` | Do the three propositions hold in the simulated stores? |
| `p8_transfer*` | Does the trip model carry over to other layouts better than a look-up table? Not in general: the table was better under P1 and P2, the model under P3 and P4. P5 is the model itself, so its lead there follows from the design. |
| `p8_scaling*`, `p8_nu_curve*` | Does the trapped share follow the scaling relation 1/(1 + 2 nu)? |

`p8_policies*` summarises each rule. Relocations are not simulated.

**The tables `p8b_*` are not simulation but exploratory** summaries of the measured store, made after the test data had been opened: `p8b_nu` (single lots against the scaling relation), and `p8b_errors`, `p8b_regression` and `p8b_windows` (whether relocations explain the larger error in window A; most of the difference between the windows remains after the corrections). They confirm nothing.

## Contents
| Path | What it is |
|---|---|
| `src/make_figures.py` | redraws the figures from the tables in `results/` |
| `src/pn_model.py`, `results/pn_params.json` | the locked trip model and its five parameters (unchanged; hashes in `PREREG_HASHES.md`) |
| `src/p1c_model.py` | the same model with free number of blocks, tiers and lane depth; `python p1c_model.py` checks that it equals the locked model draw by draw |
| `src/p4_props.py`, `results/p4_prop_*.csv`, `results/p4_scalefree*.csv` | numerical check of the three propositions, and the scale-free profile |
| `src/p1c_grid.py`, `results/p1c_grid.csv` | grid of synthetic stores: depth, trip size, tiers, blocks, lot sizes |
| `src/p8_sim.py`, `src/p8_ample.py`, `src/p8_analyse.py`, `src/p8_sizes.py`, `results/p8_*` | scenario bank: five kinds of placement rule, 64 layouts, seven lot streams; tables with the suffix `_ample` come from the run with ample lanes |
| `src/pg2_grid.py`, `src/pgmodel.py` | synthetic store with retrieval and finite lanes (earlier model version) |
| `src/krule.py` | the earliest model, which failed; kept as a comparator |
| `src/build_trips.py` | trips and the parameters s, m, p from a mission log; `--demo` runs on a synthetic log |
| `src/export_open_data.ps1`, `src/p1c_open.py`, `src/p1c_verify.py` | the model on the open lot stream of Sirri et al. (doi 10.5281/zenodo.18229759, CC BY 4.0; not copied here), and a check of the simulator |
| `results/table2_*` to `table6_*` | trips in the two logs, open lanes and errors by size, quantities and sources of trapped positions by period |
| `results/pn_*` | cross-validation and out-of-sample test |
| `results/p3a_*`, `p4_*`, `p5_*`, `p8b_*` | exploratory checks, profile by lot size and source, look-up table of the planning aid with its worked example |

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
python p8_sim.py selftest       # checks of the placement rules
```

`make_figures.py` draws every data figure of the article and its supplement except Figure 6 and panel (b) of Figure 8, which plot single lots. To rerun the scenario bank (hours), export the open data with `export_open_data.ps1`, then run `p8_sizes.py <Q.csv>`, `p8_sim.py run open`, `p8_ample.py`, and `p8_analyse.py` with `cells`, `questions`, `transfer` and `merge`, each once without and once with the word `ample`. One stream of lot sizes from the case company was run as an internal benchmark and is not included. The scripts behind the `p3a_*`, `p5_*` and most `p4_*` tables read the raw data and are not included. Some scripts overwrite their table in `results/`.

## Licence
Code: MIT (`LICENSE`). Summary tables in `results/`: CC BY 4.0 (`LICENSE-DATA`). To cite, see `CITATION.cff`.
