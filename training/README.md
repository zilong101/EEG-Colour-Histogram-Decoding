# Optional EEG and image workflow

Use the repository root for all commands. No EEG or image files are needed for the [main CPU check](../README.md).
For neural refitting use the official raw recordings and local image targets. No script downloads the study data.
All IDs are one-based within their respective partition, except array indices in NumPy.

## Environment and validation

The reference run used Python 3.10.0, Linux, PyTorch 2.8.0+cu129 and an NVIDIA RTX 3090.
Use a separate environment with a compatible CUDA driver for training.

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r training/requirements.txt
python -B training/check.py
python -B training/smoke.py
~~~

The first check only imports NumPy and reads the numeric assignments. The second uses the training packages on CPU
with synthetic samples to check temporal boundaries, shrinkage covariance, dimensions, loss and gradients.
Both require assertions to be enabled.

## Fit one participant

Obtain the original [raw data](https://osf.io/crxs4/) from [THINGS-EEG2](https://doi.org/10.17605/OSF.IO/3JK45).
Use the directory containing `sub-01` through `sub-10`. Each `ses-01` through `ses-04` needs
`raw_eeg_training.npy` and `raw_eeg_test.npy`. Only use trusted originals because these contain pickled dictionaries.
Use the raw 63-channel EEG plus its stimulus channel. For the Full condition you also need the historical
`train_Full.npy` (16,540 × 512) and `test_Full.npy` (200 × 512), both float32. These arrays are external.
If you only have photographs, follow [the alternative workflow](#exact-inputs-and-regenerated-alternatives).
Use an empty work directory with at least 16 GiB free for one participant. This estimate excludes the raw recordings and the Python environment.

~~~bash
export THINGS_RAW="/absolute/path/to/Raw_data"
export THINGS_FEATURES="/absolute/path/to/features"
export EEG_WORK="/absolute/path/to/new-work-directory"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B training/run.py prepare 1
python -B training/run.py train 1 Full
python -B verify_inputs.py --full-run "$EEG_WORK/results/Full/s01"
~~~

Prepare once per participant. Add `--pre` to `prepare` if you also want the separate Pre model.
Use a new work directory for a new dataset or implementation.
Existing markers, training histories and finished jobs in that directory are reused.
Each model uses all three seeds for model selection, takes the participant-specific median epoch count and
refits three fresh models. Test evaluation follows all three refits. Outputs include `budget.json`, histories,
`sim_{seed}.npy` (EEG queries in rows, candidates in columns) and `done.json` under
`$EEG_WORK/results/Full/s01`. Checkpoints are written to the corresponding models directory.

### Checking a completed Full run

`--full-run` accepts one results directory for any of the ten participants. It reconstructs the
three validation choices from the loss histories, checks the median budget and the three refit
lengths, and recalculates tie-aware top-1 and top-5. It compares capped ranks, Full target comparisons
and tie counts with `data/ranking.npz`. The final exact check uses the SHA-256 of each 200 × 200
similarity matrix in little-endian float32 row-major order, without its NumPy header.
A different GPU or software stack can change individual scores. A failed exact check indicates a numerical
difference even if the displayed accuracies agree.

### Validation on participant 01

A clean export of the training code was run in an empty working directory with the four original
recording sessions and both archived Full targets. The run used the existing Linux, Python 3.10.0,
PyTorch 2.8.0+cu129 and RTX 3090 environment. It started from raw EEG and newly initialised networks.
The two image feature files were verified by hash. They were not regenerated in this run.

| Seed | Best validation epoch | Refit epochs | Top-1 | Top-5 |
|---:|---:|---:|---:|---:|
| 42 | 12 | 12 | 16.00% | 41.00% |
| 123 | 16 | 12 | 14.00% | 42.00% |
| 2026 | 11 | 12 | 12.50% | 35.50% |

The mean over seeds was **14.17% top-1** and **39.50% top-5** for this participant.
The four Full EEG input arrays and all 120,000 similarity values matched the original run exactly.
These values describe one participant. The [main table](../reference/table1.csv) reports the ten-participant estimates.

### Neural conditions

| Condition argument | Input pair under THINGS_FEATURES |
|---|---|
| Full, Early, Pre, NoMVNN, Object, Surround, Shuffled | train_Full.npy and test_Full.npy |
| Whole, Lonly, abOnly | train and test files with the corresponding suffix |
| CLIPA, CLIPB | train_CLIP.npy and test_CLIP.npy |

The condition list and fixed experiment parameters are recorded in [settings.json](settings.json).
The original implementation retains constants in source. The JSON is a reference record, so editing a field alone will not reconfigure training.
The neural models use seeds 42, 123 and 2026. The split, trial sampling and shuffle seeds are also recorded.

## Exact inputs and regenerated alternatives

The archived targets are **external**. This repository does not provide an unconditional public download of them.
The complete original set of training mask pixels was not retained. Refitting with the exact image targets starts at the archived
train and test arrays listed in [features.csv](reference/features.csv). The default training command checks the two required arrays by shape, dtype and SHA-256 of the C-order values. Access to the raw recordings alone is insufficient.

If you have authorised copies, the following optional checks validate the ten arrays, test mask pixels, ordered image roots and neighbours.
Each check can be run separately. The mask directory must contain `original.npz`, with optional `gs1.npz` and `gs2.npz`.
Each archive uses the key `masks`, a 200 × 500 × 500 Boolean array in official test order.

~~~bash
python -B training/check.py --features "$THINGS_FEATURES"
python -B training/check.py --masks "$MASK_DIR"
python -B training/check.py --images "$TRAIN_IMAGES" "$TEST_IMAGES"
python -B training/image_targets.py check-test "$TEST_IMAGES" "$THINGS_FEATURES/test_Full.npy" "$MASK_DIR/original.npz"
python -B verify_inputs.py --histograms "$THINGS_FEATURES/test_Full.npy"
python -B verify_inputs.py --scores "$EEG_WORK/results"
~~~

The last command requires all 360 similarity files and tests exact agreement of the stored rank summaries. Independently trained models can differ across hardware and library versions.

For new local targets, set `TRAIN_IMAGES` and `TEST_IMAGES` to the two extracted [image folders](https://osf.io/y63gw/).
The loaders sort two-level relative paths and check an order digest before feature extraction. Use trusted local checkpoints and an empty feature directory.
Set `SAM_CKPT` to `sam_vit_h_4b8939.pth` and `CLIP_CKPT` to the ViT-H-14 LAION-2B s32B b79K OpenCLIP safetensors file.
Install optional image dependencies only if needed. Use a matching torchvision CUDA build on GPU.

~~~bash
python -m pip install -r training/requirements-images.txt
python -B training/build_targets.py sam test "$TEST_IMAGES" "$SAM_CKPT" "$THINGS_FEATURES"
python -B training/build_targets.py sam train "$TRAIN_IMAGES" "$SAM_CKPT" "$THINGS_FEATURES"
python -B training/image_targets.py marginals "$THINGS_FEATURES"
python -B training/image_targets.py whole "$TRAIN_IMAGES" "$TEST_IMAGES" "$THINGS_FEATURES"
python -B training/build_targets.py clip test "$TEST_IMAGES" "$CLIP_CKPT" "$THINGS_FEATURES"
python -B training/build_targets.py clip train "$TRAIN_IMAGES" "$CLIP_CKPT" "$THINGS_FEATURES"
~~~

The SAM helper selects the highest predicted IoU for a box spanning 10% to 90% of each image dimension.
It also writes `original.npz` for the test partition. Here "original" denotes the SAM method. Run
`python -B training/check.py --masks "$THINGS_FEATURES"` to determine whether the actual pixels match the historical masks.
The RGB images are converted to CIELAB. Object and complement each contribute 4 × 8 × 8 bins, Gaussian-smoothed and independently normalised.
Grounded-SAM masks enter only the RSA sensitivity analysis. This workflow does not regenerate those two alternatives.

A fresh segmentation can change individual pixels. New embeddings can also differ numerically. To run a distinct analysis with newly generated arrays,
use `python -B training/run.py train 1 Full --alternative-targets`. Its models and results are isolated under
`$EEG_WORK/alternative/<input-digest>/`. Do not combine these runs with the archived estimates.

## Audit records

| File in reference/ | Meaning |
|---|---|
| split_ids.json | Actual ordered fit, validation, refit and test image IDs per participant |
| event_ids.npz | Within-recording event numbers, including probes in the numbering. Example key `s01_ses1_fit` |
| split_audit.csv | Included counts and minimum gap between fitting and validation triggers |
| surround_ids.npz | Donor IDs within each stage and seed, keyed like `s01_fit_42`. The fit permutation varies by participant |
| selected_epochs.csv | Three validation choices and the refit budget per condition and participant. Reference only |
| ratings.csv | Consensus, subsequent independent grades A and B from the same two assessors, area fraction, predicted IoU and automatic inclusion |
| mask_hashes.csv | SHA-256 of the C-order Boolean pixels per image in each of the three test sets |
| image_order.json | SHA-256 of sorted relative paths in UTF-8 with one LF per path |
| channels.txt | EEG channel order |

The fitting and validation events use disjoint sequences and disjoint stimulus concepts for the selected targets.
The refit set is independently selected from the official training recordings. It is not formed by concatenating fit and validation rows.
Validation uses fitting-derived whitening. Test uses refit-derived whitening. The Early epoch is limited before resampling.
The displayed 200 test candidates remain fixed for mask-stratified retrieval.
