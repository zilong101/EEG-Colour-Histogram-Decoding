# Colour histograms support natural-image decoding from EEG

This study investigates how interpretable colour statistics contribute to EEG-based natural-image retrieval. Using separate CIELAB histograms for objects and their surroundings, we examine the retrieval information carried by regional colour distributions and how colour similarity among competing images affects retrieval performance for identical EEG queries.

Core analysis code and participant-level results for the revised study using THINGS-EEG2.
The quickest check starts with compact prediction ranks and individual measurements.
It uses one Python package, runs offline after installation and requires no GPU, photographs, EEG files or pretrained weights.

## Supplementary tables

The [Excel workbook for Tables S1–S8](supplementary/Tables_S1-S8.xlsx) contains 56 worksheets covering the methods and results, plus an index.
Download the workbook and select a table number on the **Contents** sheet to open the corresponding worksheet.
Cells retain their unrounded values. You can read the tables without installing Python.

| Tables | Contents |
|---|---|
| S1–S2 | Image partitions, training settings, colour checks and retrieval results by participant and seed |
| S3–S4 | Repetition counts, sequence position, mask ratings for each test image and sensitivity to mask quality |
| S5–S6 | Fixed-query comparisons, neighbour IDs, representational similarity and visual controls |
| S7–S8 | Sensor ablation, prestimulus tests and baseline controls |

## Two ways to use this repository

| Goal | Entry point | Additional study inputs |
|---|---|---|
| Recompute the main tables, fixed-query effects and group tests | `python -B reproduce.py` | None |
| Refit the Full model and check a participant's retrieval scores | [Training instructions](training/README.md#fit-one-participant) | Raw EEG, the archived training and test histograms, and a CUDA GPU |

The repository includes code, numerical assignments, anonymous ratings, model results and checksums.
The mask pixels and visual feature arrays are held separately. The [image workflow](training/README.md#exact-inputs-and-regenerated-alternatives)
can generate new targets from local photographs. Fresh segmentations can differ from the historical ones.
A [record of the single-participant validation](training/README.md#validation-on-participant-01) gives the actual refit results and the external inputs used.

## Run the CPU check

Use Python 3.10, as tested on Linux. Run these commands from the repository root.

~~~bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B reproduce.py
~~~

On Windows use `.venv\Scripts\activate` for activation. Leave Python assertions enabled.
A successful run ends with `PASS core reproduction` and creates CSV files under `output/`.
To use a different directory, pass `--out /path/to/empty/directory`. Repeating the command replaces the generated CSVs.
No code in this check contacts a server. A nonzero exit indicates a failed check.

| Quantity | Expected estimate |
|---|---:|
| Full, 80 test presentations, 200 candidates | 13.48% top-1 |
| Early, 80 test presentations | 7.80% top-1 |
| Pre, 80 test presentations | 0.53% top-1 |
| Full, consensus Good queries, all 200 candidates | 14.07% top-1 |
| Same queries, ten object neighbours versus all 199 alternatives | −4.75 percentage points in pairwise accuracy |
| Same queries, ten surround neighbours versus all 199 alternatives | −5.37 percentage points in pairwise accuracy |
| Object minus surround RSA, unadjusted predictors and then four visual controls | Cluster-corrected p = 0.0390625 and 0.0654296875 |

The ten participants are the inferential units. Each neural estimate first averages three seeds within participant.
The final fitting average used four presentations per training image. The two neighbour effects are pairwise comparisons
and the reference set includes the ten neighbours. They have a different denominator from 200-way top-1 accuracy.

## What the check computes

| Paper result | Starting data | Recomputed outputs |
|---|---|---|
| Tables 1 and 2, Tables S2a, S2d and S2e | Capped per-candidate ranks, seed labels, query grades | Top-1/5 including ties, participant SEM, within-participant seed SD, seven query subsets, 10,000 shared label permutations and BH correction |
| Table S2b, S3b, S4f, S5b, S7c and S7d | Query scores, individual repetition and sensor losses, fixed neighbours | 74 paired tests in six BH families, effects, 50,000 participant resamples and all 1,024 sign patterns |
| Table S2c | The same query scores | Ten sensitivity intervals from 20,000 crossed participant/query draws, fixed candidate pool |
| S3c, S3e and S8b | Repetition scores, matched positions and window scores | Clean40, window × position, simple effects and Early versus Pre with four Holm families |
| Figure 5B and Table S5 | Full target comparisons and neighbour IDs | Four fixed-query effects, 40 participant differences and adjusted tests |
| Figure 6, Tables S6b and S6d | Participant regression coefficients over time | Joint maximum-cluster inference across 33 segmentation curves and 22 visual-control/component curves, respectively |

The fixed-query tests are part of the 74 paired tests. The group RSA code starts after the regression fits.
The repeated-presentation and electrode analyses start after the original network evaluations. The repository does not
refit every RSA model, regenerate every auxiliary control or render manuscript artwork.
See [training](training/README.md) for the independent
EEG preparation, 12 neural conditions, optional image processing and the limits of historical reconstruction.

## File guide

- `reproduce.py`, `core.py` and `rsa.py` implement the CPU analyses. `reference/` contains targets for numerical checks. It is read after computing each estimate.
- `data/ranking.npz` stores experiment order, 12 × 10 × 3 × 200 × 200 counts of strictly better candidates capped at five, true-target tie counts and signed Full target-minus-alternative comparisons. Tied candidates split the places remaining at each cut-off. The data support both ranks in the paper. Arbitrary lower ranks cannot be recovered.
- `data/participants.csv`, `seeds.csv` and `fixed_query_by_participant.csv` are unrounded comparison files. Accuracies are fractions. Fields ending in `_pp` are percentage points. The table displays follow the manuscript's decimal rounding convention.
- `data/neighbours.csv` uses one-based test IDs. The query itself is excluded. `verify_inputs.py` can independently reconstruct all neighbour IDs from external histogram targets. Its `--full-run` option checks a single completed training run against the archived selections, rankings, metrics and [similarity checksums](reference/full_score_hashes.csv).
- `data/full_repetitions.csv` includes the Full position conditions. `window_repetitions.csv` adds Early and Pre at matched counts. These scores and `sensors.csv` drops are fractions. In `position.csv` the scores are percentages and the differences are percentage points. The interaction uses middle minus final, while the separate Full position contrast uses final minus middle.
- `data/rsa_*.csv` gives coefficients, participant indices and window centres in milliseconds. `segmentation_subsets.csv` lists the 1-based image IDs in each segmentation analysis. The duplicate Base check is excluded from the 22-curve family.
- `training/reference/` contains the exact numeric assignments, parameter records, per-image grades and fingerprints. The original test mask pixels are **not bundled**. The distinction is important for independent segmentation checks.
- [RIGHTS.md](RIGHTS.md) identifies external inputs, upstream notices and sharing limits. For a local integrity check on Linux run `sha256sum -c SHA256SUMS` before changing any files.

## Data sources and acknowledgements

This study uses the THINGS-EEG2 dataset released by
Gifford et al. (2022) and the THINGS image database
described by Hebart et al. (2019).

Details of third-party software, implementation sources
and applicable licences are provided in [RIGHTS.md](RIGHTS.md).
