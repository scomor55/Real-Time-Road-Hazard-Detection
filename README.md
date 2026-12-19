# Real-Time Road Hazard Detection

### Predicting road-user trajectories at an urban intersection to warn of traffic conflicts before they happen

From drone trajectories of a signalized intersection, the system predicts where every road user will be in the next seconds,
computes the time-to-collision (TTC) between them, and raises a warning when two of them are heading for a conflict.
The core of the project is a trajectory-prediction model that we develop and train ourselves, compared step by step with physics baselines.

> Semester project for the course **Methods and Applications of Artificial Intelligence**.

**Status:** 🚧 Final stage (submission 25.12.2026). Physics baselines, reference conflicts, a first warning prototype and the learned trajectory models are done; the chosen model was measured once on both test sets on 18 December (see [Results](#results)).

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

## Results

**Final test, measured once on 18 December after the model was chosen on validation.** Moving motor vehicles, ADE up to 3 s (average error over the first 3 s), mean of 3 seeds, 95 % interval from a bootstrap over 60 s blocks. Test A is an unseen recording of TI, test B (FIDRT) an intersection that was never used for training or model selection.

| Method | Validation (report half) | Test A (TI rec. 2, 9,650 windows) | Test B (FIDRT, 41,962 windows) | Error at 5 s, test A / B |
|---|---|---|---|---|
| Constant velocity | 1.195 | 1.576 | 1.564 | 9.85 / 10.42 m |
| Constant acceleration with stop (CA + stop) | 1.032 | 1.246 | 1.071 | 8.40 / 7.49 m |
| MLP | 0.787 | 1.011 | 0.883 | 6.49 / 6.30 m |
| MLP + neighbours (flat list) | 0.758 | 1.040 | 0.942 | 6.31 / 6.43 m |
| GRU | 0.761 | 0.948 | 0.858 | 6.10 / 6.13 m |
| LSTM | 0.760 | 0.955 | 0.856 | 6.13 / 6.11 m |
| CNN (TCN) | 0.767 | 0.957 | 0.863 | 6.16 / 6.16 m |
| Flat encoder + attention over neighbours | 0.618 | 0.896 | 0.824 | 5.40 / 5.50 m |
| GRU + signal + attention over neighbours | 0.609 | 0.863 | 0.826 | 5.12 / 5.64 m |
| **GRU + attention over neighbours (chosen)** | **0.610** | **0.880** [0.831, 0.938] | **0.811** [0.794, 0.827] | **5.32 / 5.47 m** |

![Final test](results/evaluation/03_final_test.png)

- **Primary result (rule 11):** the chosen model is better than CA + stop on both test sets: test A −0.366 m (−29 %, interval −0.429 to −0.314 m), test B −0.260 m (−24 %, interval −0.284 to −0.236 m). CA + stop reproduces the earlier physics numbers to the two recorded decimals (sanity check, rule 14).
- **Secondary:** by rule 11 the chosen model is better than every other finalist on both tests (paired intervals exclude 0), except the model with the signal on test A. The differences of 1 to 2 cm to the other attention models are within twice the seed spread, so they are small. The MLP with neighbours as a flat list, level with the GRU on validation, is the weakest learned model on both tests and worse than the MLP without neighbours (+0.029 m and +0.059 m).
- **Signal hypothesis (rules 12 and 16):** on test A, which has no period with a shifted signal record, the model with the signal is 0.017 m better (interval 0.0075 to 0.026 m), and 0.029 m better for vehicles that start from standstill; for all vehicles standing now there is no difference, because the gain for those that start is offset by a loss for those that stay. The differences are smaller than twice the seed spread. This is consistent with the explanation that the quality of the signal record limits the gain on validation, but it is not a proof. On test B, an intersection the model has never seen, the model with the signal is worse (by 0.015 m outside shifted periods) and much less stable across seeds for standing vehicles.
- **Without the look-ahead of the smoothing (rule 13, `results/final_raw/`):** trained and measured on raw positions, the same architecture gets 0.945 m on test A and 0.875 m on test B, against 1.378 m and 1.143 m for CA + stop on the same raw history: −31 % and −23 % (intervals −0.494 to −0.383 m and −0.294 to −0.244 m). Even against CA + stop with the smoothed history, which has the look-ahead, the model trained on raw history is better by 24 % and 18 % (paired, from `window_ade.npz` of both runs), so the look-ahead does not explain the advantage. The target stays the smoothed future in both runs. Models trained on smoothed positions lose much of their gain when they get raw input (GRU + neighbours 1.177 / 0.974 m), so a real-time system has to be trained on the kind of positions it will see.
- **Speed:** the chosen model (311,140 parameters) needs about 0.02 ms per window in batches of 1,024 and 0.7 ms for a single window on a laptop CPU (forward pass only, without building the neighbour features).
- The choice was made on validation before the test and is not changed by it. Everything is in `results/final/` (with the SHA-256 of the tested weights); the weights are in `results/final_models/`.

**How the model was chosen (validation, 3 seeds per model).** Every experiment changes one thing against a named reference (`configs/models.yaml`, `results/experiment_log.csv`, `results/experiments/`).

| Step | ADE up to 3 s | Decision |
|---|---|---|
| MLP over 2 s of one road user, in its own frame | 0.810 ± 0.012 m | first learned model, better than physics |
| Learning rate halved on plateau | 0.787 ± 0.001 m | recipe for all later models |
| + signal state, + neighbours as a flat list | 0.771 / 0.758 m | both help on validation (the flat list does not hold up on the tests) |
| GRU over the history (LSTM, CNN: same or worse) | 0.761 ± 0.001 m | reading in order helps |
| **GRU + attention over the 8 nearest neighbours** | **0.610 ± 0.002 m** | largest step; checked for leakage by an independent review |
| + signal / + dropout / lower learning rate / three futures | 0.609 / 0.608 / 0.614 / 0.637 m | none recognised better |

**Unseen intersection.** Trained on FI only and measured on TI, every learned model is worse than CA + stop (GRU + neighbours 1.437 ± 0.154 m, GRU 1.378 m, MLP + neighbours 1.543 m, CA + stop 1.224 m). The chosen family passes the check written before the run only because its seeds spread widely; on the TI windows of the train part, reported by rule 8, the difference is +0.306 m (interval +0.20 to +0.43 m), more than twice the spread, so there it would not pass. A descriptive analysis after the result points to speed: at FI only 0.1 % of moving vehicle windows are faster than 12 m/s, at TI 12.8 %, and for vehicles going straight above 12 m/s the models trained on FI predict about 37 m in 3 s where the vehicles drive 44 m. The chosen model is trained on TI and FI; test B shows how it does on a new intersection.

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
│   ├── 09_results_for_reviewers.ipynb  # all experiments, the choice and the final test (runs in Colab)
│   └── 10_causal_smoothing.ipynb # smoothing that uses only the past, for a live system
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
│   ├── data/             # loading FLUID, windows and split, signal state, neighbours, causal smoothing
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
2. Run the notebooks in order: `fluid.ipynb`, `02_split_baselines.ipynb`, `03_conflicts.ipynb`, `04_warnings.ipynb`, `05_leakage_checks.ipynb`, `06_all_intersections.ipynb`, `07_mlp.ipynb`, `08_evaluation.ipynb`, `10_causal_smoothing.ipynb` (`09_results_for_reviewers.ipynb` is the Colab check of the final test).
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
   The arguments of the final evaluation are in `results/final/settings.json` (experiments, chosen model, code commit, SHA-256 of the weights). In a clone the test command refuses to run, because `results/final/` already records the single test.
5. **Without training:** `notebooks/09_results_for_reviewers.ipynb` downloads the data, rebuilds the windows and recomputes the chosen model's test numbers from its committed weights in `results/final_models/` (Colab: Runtime → Run all; it reads the `main` branch). The other finalists and the raw-history models need training to be recomputed.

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
