# Real-Time Road Hazard Detection

### Predicting road-user trajectories at an urban intersection to warn of traffic conflicts before they happen

From drone trajectories of a signalized intersection, the system predicts where every road user will be in the next seconds,
computes the time-to-collision (TTC) between them, and raises a warning when two of them are heading for a conflict.
The core of the project is a trajectory-prediction model that we develop and train ourselves, compared step by step with physics baselines.

> Semester project for the course **Methods and Applications of Artificial Intelligence**.

**Status:** 🚧 In development (submission 25.12.2026). Physics baselines, reference conflicts, a first warning prototype and a first learned model (MLP, validation only) are done; further models are in progress.

---

## How it works

```
Trajectories (FLUID, 10 Hz, metres)
  → windows: last 2 s of each road user
  → predictor: constant velocity | constant acceleration | learned model (MLP → GRU → + signal state → + neighbours)
  → predicted trajectories, 5 s ahead
  → TTC between road users along the predicted trajectories
  → warning, evaluated against reference conflicts (TTC < 1.5 s)
```

## Data

[FLUID](https://doi.org/10.6084/m9.figshare.29974954) (Chen et al., 2025, CC BY 4.0): drone video and trajectories of signalized intersections with signal timings.
We use all three intersections: TI (T-intersection, 3 recordings, 78 min), FI (four-leg, 8 recordings, 170 min) and FIDRT (four-leg with separate right-turn lanes and protected left turns, 3 recordings, 57 min), together 5.1 hours and 20,860 road users.

The data has several problems we found and handle (rotated velocity columns, oversized boxes, duplicated tracks, unreliable annotated conflicts, positions smoothed with future frames).
They are listed in [`data/README.md`](data/README.md).

**Split:** the first 80 % / last 20 % of TI recordings 1 and 3 and of all FI recordings are train / validation, separated by a guard gap so that no moment belongs to both.
There are two test sets: **test A** is TI recording 2 (a known intersection, a recording never used in training) and **test B** is all of FIDRT (an intersection the models never see), which shows whether a model learned how road users move or only the lanes of the training intersections.

## Results so far

**Trajectory prediction, test A (TI recording 2), moving motor vehicles (9,650 windows).** ADE = average error up to 3 s; miss = error above 2 m.

| Method | ADE up to 3 s | Error at 3 s | Miss at 3 s | Error at 5 s |
|---|---|---|---|---|
| Constant velocity (velocity from the last 0.1 s) | 1.58 m | 4.05 m | 72.9 % | 9.85 m |
| Constant acceleration (acceleration from the last 1.0 s) | 1.57 m | 4.15 m | 66.8 % | 11.30 m |
| Constant acceleration with stop (velocity from 0.5 s, acceleration from 1.0 s) | **1.25 m** | 3.19 m | 53.4 % | 8.40 m |

**Test B (FIDRT, 41,962 windows).**

| Method | ADE up to 3 s | Error at 3 s | Miss at 3 s | Error at 5 s |
|---|---|---|---|---|
| Constant velocity (velocity from the last 0.1 s) | 1.56 m | 4.14 m | 78.4 % | 10.42 m |
| Constant acceleration (acceleration from the last 1.0 s) | 1.25 m | 3.37 m | 59.7 % | 9.40 m |
| Constant acceleration with stop (velocity from 0.5 s, acceleration from 1.0 s) | **1.07 m** | 2.78 m | 52.9 % | 7.49 m |

All settings were chosen on validation (TI and FI); each test set was measured once. The choices are the same as with TI alone. Learned models must beat these numbers on both test sets.

**First learned model: MLP (validation only).** Learned models are compared on validation (TI and FI, moving motor vehicles, 34,100 windows); the test sets are measured once, after the final model is chosen. Mean ± standard deviation over 3 seeds.

| Method | ADE up to 3 s | Error at 1 s | Miss at 3 s | Error at 5 s |
|---|---|---|---|---|
| Constant velocity (velocity from the last 0.1 s) | 1.19 m | 0.48 m | 60.9 % | 7.40 m |
| Constant acceleration with stop | 1.02 m | 0.41 m | 52.4 % | 7.39 m |
| MLP, coordinates of the intersection | 1.08 ± 0.03 m | 0.55 m | 49.3 % | 5.49 m |
| MLP, coordinates of the road user | **0.81 ± 0.01 m** | 0.34 m | 42.0 % | 5.28 m |

The MLP sees the last 2 s of one road user, rotated so that it drives along the x axis, and its type. An MLP without the rotation is 0.02 m better on validation, but only because it uses the direction on the map: trained on FI alone and measured on TI it gets 2.03 m, against 1.26 m with the rotation (CA with stop: 1.22 m). Details in `notebooks/07_mlp.ipynb`; every experiment is listed in [`results/experiment_log.csv`](results/experiment_log.csv).

**Reference conflicts (TI):** 13 events with TTC < 1.5 s (10 per hour) and 52 with TTC < 2.0 s, after removing tracking errors, vehicles passing in neighbouring lanes, and the first and last second of every track (where the image border cuts the boxes).

![Where conflicts happen](results/conflicts/02_conflict_map.png)

**Warning prototype (physics baselines, test recording).** A warning is raised when the footprints of two road users touch along their predicted trajectories within a horizon chosen on the development recordings.
Constant velocity warns before 8–9 of the 13 conflicts that can be warned at all (TTC < 2.0 s), but with a median lead of under 1 s and 23–50 false alarms per hour; constant acceleration raises about 1,200 false alarms per hour.
About half of all conflicts cannot be warned with this camera, because one road user enters the view just before the conflict.

![Warning trade-off](results/warnings/01_warning_curve.png)

## Choosing a model

The rules were written down before the experiments they apply to (the night of 9 December; the working notes with times are in the project diary).

1. **Main metric:** ADE up to 3 s on moving motor vehicles of validation (TI recordings 1 and 3, all FI recordings).
2. **Two halves of validation.** Validation is cut into 60 s blocks of the moment "now" that alternate between a *stop* half (early stopping, learning-rate schedule) and a *report* half (the numbers used to compare models). Physics baselines are measured on the same report half.
3. **Three seeds per model.** A difference between two models counts only if it is larger than twice the larger of their two seed spreads (standard deviation, ddof = 1) **and** the 95 % interval of the paired difference excludes 0 (bootstrap over 60 s blocks, errors averaged over the seeds of each window, the same resamples for both models). Otherwise the simpler model wins (fewer parameters, faster). `python -m scripts.compare_experiments --reference <a> --experiments <b> ...`
4. **One change at a time.** Every experiment in `configs/models.yaml` changes one thing against a named reference. The sequence models also get a different input layout (21 × 4 with displacements); the control experiment `flat` has that input without a sequence encoder.
5. **Unseen intersection.** A finalist trained on FI only and measured on all TI validation windows must not be worse than constant acceleration with stop on the same windows by more than twice its seed spread.
6. **Tests once.** Test A (TI recording 2) and test B (FIDRT) are opened only after the choice is committed: `python -m scripts.evaluate_final --experiments ... --chosen <model> --confirm-test`. The script refuses to measure them again. Validation-only runs go to `results/final_val/`.
7. **No future in the inputs.** Forbidden columns (computed from the whole track) are checked by code before training; the signal state and the neighbours are taken at "now". The published positions are smoothed with a centred filter (about 0.4 s of future at "now"), so the chosen model is also trained and measured on raw positions (`history: raw`).

### How the test will be read (written on 11 December, before the test and before the last validation results)

8. **Unseen-intersection check, exactly.** A model passes if its ADE on all TI validation windows minus that of CA + stop is at most twice its seed spread. The rule-3 verdict is reported next to it but does not decide. The check of `gru_neighbours` also covers its recipe variants (`gru_nb_k3`, `gru_nb_dropout`, `gru_nb_lr3e-4`: same architecture and inputs); any other chosen model gets its own FI-only run before the test. Reported only: the same difference on the TI windows of the train part, which FI-only models have not seen either.
9. **Ties.** `gru_neighbours` (default recipe, one future) stays unless a variant is recognised better by rule 3. If several are, the lowest ADE wins only if it is recognised better than the others too, otherwise the order is `gru_nb_lr3e-4`, `gru_nb_dropout`, `gru_nb_k3`. No new combinations after these results.
10. **Finalists (fixed):** the chosen model, `gru_neighbours`, `gru`, `mlp_neighbours`, `gru_signal_neighbours`, `flat_attn_neighbours`, `cnn`, `lstm`, `mlp_plateau`. The Transformer and the MLP tuning runs are not measured on the tests.
11. **Primary result:** the chosen model against CA + stop, ADE up to 3 s on moving motor vehicles, test A and test B separately, paired bootstrap over 60 s blocks. Secondary: the chosen model against every other finalist (a difference only if the 95 % interval excludes 0). Subgroups are descriptive. Test results do not change the choice and are not measured again.
12. **Signal hypothesis:** `gru_signal_neighbours` is better than the chosen model on test A, which has no period with a shifted signal record (secondary: vehicles starting from standstill on test A, and test B outside shifted periods). A difference would be consistent with the explanation that the quality of the signal record limits the gain, not a proof of it.
13. **Raw history on the tests:** `gru_neighbours_raw` and `gru_raw`, plus `gru_neighbours` and `gru` given raw input although they were trained on smoothed positions (labelled as such). The physics settings are chosen again on the stop half of validation.
14. **Sanity check first:** CA + stop must reproduce the physics results above (test A 1.25 m on 9,650 windows, test B 1.07 m on 41,962 windows). Both test sets were already used for the physics baselines, and test A also for the warning prototype, so "once" applies to the learned models. The SHA-256 of every finalist's weights is committed before the test and written into `results/final/settings.json`.

*Added on 18 December at 00:05, before the result of the last candidate (`gru_nb_lr3e-4`) and before the test, after a fifth review:*

15. **Raw history if a recipe variant is chosen.** If the chosen model is `gru_nb_dropout` or `gru_nb_lr3e-4` (same architecture and inputs as `gru_neighbours`), the raw-history run stays as in rule 13 and the chosen model is added with raw input, labelled "trained smoothed". No new raw training.
16. **Vehicles standing now.** "Starting from standstill" is defined by the future (the vehicle did start), so it favours a model that predicts starts too often. The final evaluation therefore also reports all motor vehicles that stand now (those that start and those that stay), and the signal hypothesis is read on both.
17. **Interrupted test.** If the test run stops because of something outside the code (restart, power), it is run once more with the same command and the same weights (same SHA-256); the record of the interrupted run is kept and both are reported. A rerun after a code error is reported as such.

## Repository structure

```
├── configs/              # parameters (windows and split, baselines, models, conflict definition, warnings)
├── data/                 # data instructions and known data problems (data itself is not in git)
├── docs/                 # problem definition
├── notebooks/
│   ├── fluid.ipynb               # 01 exploratory data analysis
│   ├── 02_split_baselines.ipynb  # split, windows, constant velocity and acceleration
│   ├── 03_conflicts.ipynb        # reference conflicts (TTC) and comparison with FLUID annotations
│   ├── 04_warnings.ipynb         # early warnings from predicted trajectories (prototype)
│   ├── 05_leakage_checks.ipynb   # forbidden input columns; smoothed positions contain 0.4 s of future
│   ├── 06_all_intersections.ipynb  # TI, FI and FIDRT: overview, split with test B, baselines
│   ├── 07_mlp.ipynb              # first learned model: MLP, coordinate frames, unseen intersection
│   ├── 08_evaluation.ipynb       # errors by subgroup, bootstrap intervals
│   └── 09_results_for_reviewers.ipynb  # all experiments, the choice and the final test (runs in Colab)
├── results/
│   ├── experiments/      # one JSON per experiment (3 seeds), comparisons by the selection rule, summary
│   ├── final/            # the single test run: summary, paired differences, subgroups, settings with SHA-256
│   ├── final_raw/        # the same with history from raw positions
│   ├── final_models/     # weights of the chosen model (3 seeds) and its settings
│   ├── experiment_log.csv  # every experiment with its conclusion
│   └── ...               # figures and tables of the notebooks
├── scripts/
│   ├── make_windows.py, make_signal_features.py, make_neighbour_features.py   # data preparation
│   ├── train_model.py, run_experiments.py      # training (named experiments in configs/models.yaml)
│   ├── compare_experiments.py                  # the selection rule
│   ├── summarize_experiments.py                # all experiments next to the physics baselines
│   └── evaluate_final.py                       # validation, and the tests once with --confirm-test
├── src/
│   ├── baselines/        # physics baselines
│   ├── conflicts/        # TTC, conflict events, comparison with annotations, warnings
│   ├── data/             # loading FLUID, windows and split, signal state, neighbours
│   ├── evaluation/       # metrics, subgroups, bootstrap intervals, saving predictions
│   ├── models/           # coordinate frames, MLP, sequence models and attention over neighbours
│   ├── training/         # model inputs, training loop, early stopping, checkpoints
│   └── viz/              # shared chart style, block diagram of a model
├── tests/                # checks on cases with a known answer
├── CONTRIBUTING.md       # how we work: branches, pull requests, shared formats
└── requirements.txt
```

## Reproducing the results

```bash
git clone https://github.com/scomor55/Real-Time-Road-Hazard-Detection.git
cd Real-Time-Road-Hazard-Detection
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the FLUID CSV files into `data/FLUID/` (see [`data/README.md`](data/README.md)).
2. Run the notebooks in order: `fluid.ipynb`, `02_split_baselines.ipynb`, `03_conflicts.ipynb`, `04_warnings.ipynb`, `05_leakage_checks.ipynb`, `06_all_intersections.ipynb`, `07_mlp.ipynb`.
   Notebooks 02–05 use TI only; 06 uses all three intersections and saves the windows for the models (`data/processed/windows.npz`, also built by `python -m scripts.make_windows`).
   Notebook 07 trains the MLPs if their checkpoints are missing (`python -m scripts.train_model`, about 2 minutes per seed on a laptop CPU; 27 runs in total).
3. Run the checks: `python -m pytest tests`
4. Models (from the repository root; CPU threads with `TRAIN_THREADS`, default 6):
   ```bash
   python -m scripts.make_windows                 # data/processed/windows.npz (+ --raw: windows_raw.npz)
   python -m scripts.make_signal_features         # signal state at "now" per window
   python -m scripts.make_neighbour_features      # 8 nearest road users at "now" (+ --raw)
   python -m scripts.run_experiments gru gru_neighbours ...     # any names from configs/models.yaml, 3 seeds each
   python -m scripts.run_experiments gru_neighbours --train-on FI   # unseen-intersection check
   python -m scripts.summarize_experiments        # results/experiments/summary.csv
   python -m scripts.compare_experiments --reference gru --experiments gru_neighbours
   python -m scripts.evaluate_final --experiments ... --chosen ... --confirm-test   # once
   ```

In Google Colab, set `FLUID_DIR` to the data folder on Drive (the first cell of each notebook shows how).

## Problem definition

Research questions, measurable goals, scope and limitations: [`docs/problem_definition.md`](docs/problem_definition.md).

## Team

| Member | Role |
|---|---|
| Emir Duvnjak | Models: architectures, training, optimisation |
| Denan Poturak | Data and evaluation |
| Hamza Hrnjić | Conflicts and warnings, visualisations, poster |
| Safet Čomor | Problem definition, code and documentation |

## Use of AI tools

Parts of the code, documentation and analysis were developed with the help of an AI assistant (Claude, Anthropic). The team ran and reviewed every result in this repository.

## References

- Chen, Y. et al. (2025). *FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories.* Figshare. https://doi.org/10.6084/m9.figshare.29974954
