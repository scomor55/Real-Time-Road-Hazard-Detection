# Real-Time Road Hazard Detection

### Predicting road-user trajectories at an urban intersection to warn of traffic conflicts, and to act on them, before they happen

From drone trajectories of a signalized intersection, the system predicts where every road user will be in the next 5 seconds,
raises a warning when two of them are heading for a conflict, and lets the intersection act on the prediction:
it holds all directions on red when a vehicle is predicted to run the red light or a pedestrian is predicted to be still on the crossing when the cars get green.
The core of the project is a trajectory-prediction model that we develop and train ourselves, compared step by step with physics baselines.

> Semester project for the course **Methods and Applications of Artificial Intelligence**.

**Status:** complete (submission 25.12.2026).

## At a glance

| Question | Answer |
|---|---|
| Does a learned model predict better than physics? | **Yes.** GRU with attention over the 8 nearest road users: 0.880 m average error over 3 s on an unseen recording and 0.811 m on an unseen intersection, against 1.246 m and 1.071 m for the best physics model (−29 % and −24 %). |
| What helps the prediction most? | **The neighbours.** Attention over the 8 nearest road users lowers the validation error from 0.761 m to 0.610 m; the signal state does not carry over to a new intersection. |
| Does a better prediction give better warnings? | **It depends on the reference.** By time-to-collision under constant velocity, no. By what actually happened (two road users at the same spot within 2 s) yes: F1 0.68 against 0.55 for constant velocity on an unseen intersection, and earlier warnings at the same number of false alarms. No method is ready for use yet. |
| Can it run live? | **Yes.** The whole loop takes a median of 5 ms per frame, with 100 ms available. |
| Can the intersection act on it? | **Yes, in simulation.** Holding the signal on red turns a collision with a red-light runner into a 28.7 m gap and keeps a late pedestrian 6.1 m from the car; in ordinary traffic the model holds it for nothing 84 s per hour, constant velocity 221 s, and constant acceleration with stop 86 s, so for this step physics that knows about braking is enough. |

---

## How it works

![Pipeline](results/diagrams/pipeline.png)

At every moment, each road user's last 2 s of movement go into a predictor, which returns its positions for the next 5 s.
The footprints of every pair are moved along the predicted trajectories; a warning is raised when they would touch within the warning horizon.
Predictions are evaluated against the actual future, and warnings against reference conflicts computed from the actual trajectories.
In the last step the predictions drive the signal: a simulator built on the layout of the TI intersection shows what an all-red hold does for a predicted red-light runner or a pedestrian late on the crossing.

![Chosen model](results/diagrams/model.png)

The chosen model reads the last 2 s of one road user in its own frame with a GRU, weighs its 8 nearest neighbours with attention, and returns all 50 future points at once (311,140 parameters). Inputs, layers and training are described in [`docs/model.md`](docs/model.md).

## Data

[FLUID](https://doi.org/10.6084/m9.figshare.29974954) (Chen et al., 2025, CC BY 4.0): drone video and trajectories of signalized intersections with signal timings.
We use all three intersections: TI (T-intersection, 3 recordings, 78 min), FI (four-leg, 8 recordings, 170 min) and FIDRT (four-leg with separate right-turn lanes and protected left turns, 3 recordings, 57 min), together 5.1 hours and 20,860 road users.

| Intersection | Road users | Motor vehicles / two- and three-wheelers / pedestrians | Speed of moving motor vehicles, median | Road users in view, median (max) | Cars with an implausible box (> 8 m) |
|---|---|---|---|---|---|
| TI | 1,515 | 84.2 / 13.1 / 2.7 % | 7.7 m/s | 9 (32) | 4.9 % |
| FI | 14,824 | 38.5 / 53.7 / 7.8 % | 4.7 m/s | 40 (80) | 0.9 % |
| FIDRT | 4,521 | 51.9 / 38.3 / 9.7 % | 6.2 m/s | 46 (82) | 1.9 % |

TI is fast and quiet, mostly cars on a main road (a quarter of moving vehicles faster than 12 m/s); FI and FIDRT are slower and crowded, with many two- and three-wheelers (more than half of all road users at FI) (`notebooks/14_data_overview.ipynb`, `results/data_overview/`).

The data has several problems we found and handle (rotated velocity columns, oversized boxes, duplicated tracks, unreliable annotated conflicts, positions smoothed with future frames).
They are listed in [`data/README.md`](data/README.md).

**Split:** the first 80 % / last 20 % of TI recordings 1 and 3 and of all FI recordings are train / validation, separated by a guard gap so that no moment belongs to both.
There are two test sets: **test A** is TI recording 2 (a known intersection, a recording never used in training) and **test B** is all of FIDRT (an intersection the models never see), which shows whether a model learned how road users move or only the lanes of the training intersections.

## Results

### Trajectory prediction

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
| **GRU + attention over the 8 nearest neighbours** | **0.610 ± 0.002 m** | largest step; with the neighbours taken away the same weights give 0.89 m, with the neighbours of a random other window 0.97 m (`results/neighbour_check/`) |
| + signal / + dropout / lower learning rate / three futures | 0.609 / 0.608 / 0.614 / 0.637 m | none recognised better |

**Unseen intersection.** Trained on FI only and measured on TI, every learned model is worse than CA + stop (GRU + neighbours 1.437 ± 0.154 m, GRU 1.378 m, MLP + neighbours 1.543 m, CA + stop 1.224 m). The chosen family passes the check written before the run only because its seeds spread widely; on the TI windows of the train part, reported by rule 8, the difference is +0.306 m (interval +0.20 to +0.43 m), more than twice the spread, so there it would not pass. A descriptive analysis after the result points to speed: at FI only 0.1 % of moving vehicle windows are faster than 12 m/s, at TI 12.8 %, and for vehicles going straight above 12 m/s the models trained on FI predict about 37 m in 3 s where the vehicles drive 44 m. The chosen model is trained on TI and FI; test B shows how it does on a new intersection.

**Reference conflicts (TI):** 13 events with TTC < 1.5 s (10 per hour) and 52 with TTC < 2.0 s, after removing tracking errors, vehicles passing in neighbouring lanes, and the first and last second of every track (where the image border cuts the boxes).

![Where conflicts happen](results/conflicts/02_conflict_map.png)

### Do better trajectories give better warnings?

Two measures, because they answer different questions.

**1. Conflicts by time-to-collision (TTC), the measure we started with** (notebooks 04 and 11). A reference conflict is a moment when two road users would collide within 2 s if both kept their velocity; a warning is raised when the predicted footprints touch. By this measure the model is **worse** than constant velocity at the 2.5 s horizon: on test A it warns before 3 to 5 of 13 conflicts (constant velocity 8), on FIDRT before 71 to 86 of 437 (constant velocity 145). Both the reference and the rule are tied to constant velocity. Even the actual future used as a prediction finds only 15 of the 437, because nobody really collides.

![A real scene from test A](results/animation/01_turn_across_moped.gif)

*A real scene from test A (`notebooks/13_animation.ipynb`): constant velocity extends the car's direction in a straight line, the model expects the turn and warns 0.6 s before the reference conflict starts, constant velocity only after it has started. In a queue it is the other way round: constant velocity, like the TTC reference, warns about vehicles that brake normally behind standing ones; the model expects the braking and does not warn (`results/animation/02_queue.gif`).*

**2. Conflicts by what happened (post-encroachment time, PET)** (notebook 16, [`docs/warnings_outcome.md`](docs/warnings_outcome.md)). Two road users cross the same spot at most 2 s apart; a warning uses the same rule on the predicted paths. The definition, the horizon selection on FI and the primary result were committed before the numbers. Measured on FIDRT, an intersection the model has never seen, on the 195 conflicts (of 321) in which both road users were in view early enough:

| FIDRT, horizon chosen on FI | Conflicts warned | Warnings that were right | F1 | False alarms per hour |
|---|---|---|---|---|
| Constant velocity | 53 % | 56 % | 0.55 | 115 |
| Constant acceleration with stop | 65 % | 63 % | 0.64 | 102 |
| **GRU + neighbours (mean of 3 seeds)** | **70 %** | **67 %** | **0.68** | **95** |

- **Primary result:** F1 of the model minus constant velocity +0.14 (95 % interval +0.09 to +0.19). From raw positions, without the 0.4 s look-ahead, the advantage remains (+0.16, +0.12 to +0.21).
- **Against constant acceleration with stop** an advantage in F1 is not shown (+0.04, −0.003 to +0.08; from raw positions +0.02, −0.03 to +0.06).
- **Earlier warnings** (added after the results, descriptive): with at most 200 false alarms per hour the model warns 48 % of the conflicts at least 1 s ahead, constant velocity 19 % and constant acceleration with stop 14 %. Of the four alarm levels we computed (100, 200, 400, 800 per hour) the difference is largest at 200; at 400 it is 16 to 17 points. At the horizon chosen on FI (about 95 false alarms per hour) the shares are 26 %, 3 % and 6 %.

![Earlier warnings](results/warnings_outcome/04_early.png)

**None of the methods is a usable warning system yet.** One warning in three is false, the median lead time at the chosen horizon is 0.8 s, and 126 of the 321 conflicts could not be warned at all because a road user came into view too late. The two measures find mostly different events, so the second does not correct the first.

### Is it real time?

Yes, from given trajectories (notebook 12): smoothing, neighbours, model and conflict check together take a median of 5.1 ms per frame on test A on one CPU thread, with 100 ms available. With 100 road users in view the median is 27 ms. The conflict check in this measurement is the first rule (touching footprints); the PET rule was not timed. Detection and tracking in video are not included. A live system also needs smoothing that uses only the past (notebook 10).

![Time per frame](results/real_time/01_time_per_frame.png)

### From a warning to an action: holding the signal

A warning helps only if somebody can react. The intersection itself can: when a vehicle is predicted to enter after its red, or a pedestrian is predicted to be in a lane that is about to get green, the controller keeps **all directions on red** (an all-red hold, at most 5 s) instead of giving green to the cross traffic at once (notebook 15).

The hold is tested in a simulator, because a recording cannot show what would have happened with another signal. Lanes, stop lines, crosswalks and the signal plan are measured from the TI development recordings (test A is not used); vehicles follow the Intelligent Driver Model [2]; the live loop of notebook 12 with the chosen model is the "camera". The test cases are our own, not taken from the data used for training and testing.

![Red-light runner](results/simulation/01_red_light_runner.gif)

| Scenario | Without the hold | With the hold (chosen model) |
|---|---|---|
| A: a car runs the red, crossing its stop line 2.5 s after red | collision with the left-turning car | flagged 5.1 s before its stop line, held 5.0 s, cars 28.7 m apart |
| B: a car brakes normally for yellow | nobody at risk | held 2.7 s for nothing (constant acceleration with stop 2.7 s, constant velocity 5.0 s) |
| C: a car enters 0.2 s after red (dilemma zone) | closest gap 14.2 m | held 3.6 s, gap 29.7 m |
| D: 30 minutes of ordinary traffic | — | 84 s of holds per hour, mean of the three trainings (constant acceleration with stop 86 s, constant velocity 221 s); the one real red-light entry was flagged |
| E: a pedestrian steps on the 21 m crossing with 10 s of green left | the car hits them at about 43 km/h | flagged 5 s before the cars' green, held 4.1 s, car passes 6.1 m away |

![Late pedestrian](results/simulation/04_late_pedestrian.gif)

In A and E every predictor flags the danger, because the runner and the pedestrian keep a constant speed. The difference is the cost: constant velocity does not see a driver braking and holds the signal for nothing more than twice as long. Constant acceleration with stop, which does see braking, holds about as long as the model (86 s against 84 s per hour), so the hold itself does not need the learned model. The runs with constant acceleration and with the model's other two trainings are made by `scripts/ordinary_traffic_more.py`. The simulated drivers do not react to the runner or the pedestrian themselves, and the hold has not been tried on recordings of real red-light running (the TI development recordings have 41 such entries).

## Conclusions

1. **A learned model predicts road users clearly better than tuned physics**, also on an intersection it has never seen (−29 % and −24 % average error over 3 s), and also without the 0.4 s of future hidden in the published positions (−31 % and −23 %).
2. **The neighbours carry the gain.** Attention over the 8 nearest road users was the largest single step; the signal state helped only on the known intersection with a correct signal record. A model trained on one type of intersection is worse than physics on another, so the training data has to cover the kind of traffic the system will see.
3. **Better prediction does not automatically mean better warnings.** Judged by time-to-collision under constant velocity, the model warns worse than constant velocity, because that reference rewards constant velocity and counts normal braking as danger. Judged by what actually happened (PET), the model is better than constant velocity and warns earlier. One warning in three is still false and the median lead time is 0.8 s, so none of the methods is a usable warning system yet.
4. **Real time is not the problem.** The whole loop takes 5 ms per frame on one CPU thread; what a live system needs is smoothing that uses only the past and a model trained on positions like the ones it will see.
5. **The prediction can become an action.** In simulation, holding the signal on red prevents the collision with a red-light runner and with a pedestrian late on the crossing. For the cost in ordinary traffic, physics that knows about braking (constant acceleration with stop) is as good as the model; constant velocity holds more than twice as long.
6. **The data decides as much as the model.** Wrong velocity columns, oversized boxes, look-ahead in the positions and unconfirmed annotated conflicts all changed results; they are documented in [`data/README.md`](data/README.md) so that others using FLUID can avoid them.

**Next steps:** detection and tracking from video instead of given trajectories, checking the conflicts on video, trying the hold on recordings of real red-light running, and data from intersections outside China.

## Choosing a model

The rules were written down before the experiments they apply to (the night of 9 December; the dates are in [`docs/development_log.md`](docs/development_log.md)).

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

*Added on 18 December at 00:05, before the result of the last candidate (`gru_nb_lr3e-4`) and before the test:*

15. **Raw history if a recipe variant is chosen.** If the chosen model is `gru_nb_dropout` or `gru_nb_lr3e-4` (same architecture and inputs as `gru_neighbours`), the raw-history run stays as in rule 13 and the chosen model is added with raw input, labelled "trained smoothed". No new raw training.
16. **Vehicles standing now.** "Starting from standstill" is defined by the future (the vehicle did start), so it favours a model that predicts starts too often. The final evaluation therefore also reports all motor vehicles that stand now (those that start and those that stay), and the signal hypothesis is read on both.
17. **Interrupted test.** If the test run stops because of something outside the code (restart, power), it is run once more with the same command and the same weights (same SHA-256); the record of the interrupted run is kept and both are reported. A rerun after a code error is reported as such.

## Repository structure

```
├── .github/workflows/    # the tests run on GitHub for every push and pull request
├── configs/              # parameters (windows and split, baselines, models, conflict definition, warnings)
├── data/                 # data instructions and known data problems (data itself is not in git)
├── docs/                 # problem definition, related work, the chosen model, warnings judged by their outcome, development log
├── notebooks/
│   ├── MPVI_projekat.ipynb       # the whole project in one notebook (Bosnian); Colab: Runtime → Run all
│   ├── fluid.ipynb               # 01 exploratory data analysis
│   ├── 02_split_baselines.ipynb  # split, windows, constant velocity and acceleration
│   ├── 03_conflicts.ipynb        # reference conflicts (TTC) and comparison with FLUID annotations
│   ├── 04_warnings.ipynb         # early warnings from predicted trajectories (prototype)
│   ├── 05_leakage_checks.ipynb   # forbidden input columns; smoothed positions contain 0.4 s of future
│   ├── 06_all_intersections.ipynb  # TI, FI and FIDRT: overview, split with test B, baselines
│   ├── 07_mlp.ipynb              # first learned model: MLP, coordinate frames, unseen intersection
│   ├── 08_evaluation.ipynb       # errors by subgroup, bootstrap intervals
│   ├── 09_results_for_reviewers.ipynb  # all experiments, the choice and the final test (runs in Colab)
│   ├── 10_causal_smoothing.ipynb # smoothing that uses only the past, for a live system
│   ├── 11_warnings_model.ipynb   # warnings from the chosen model on test A, TTC-based conflicts
│   ├── 12_real_time.ipynb        # time per frame of the whole warning loop
│   ├── 13_animation.ipynb        # two real scenes: why the model and the TTC reference disagree
│   ├── 14_data_overview.ipynb    # the three intersections side by side: who, how fast, how busy, how reliable
│   ├── 15_signal_simulation.ipynb # simulation: holding the signal on red for a predicted red-light runner or a late pedestrian
│   └── 16_warnings_outcome.ipynb # warnings judged by what happened (PET), FIDRT and test A
├── results/
│   ├── experiments/      # one JSON per experiment (3 seeds), comparisons by the selection rule, summary
│   ├── final/            # the single test run: summary, paired differences, subgroups, settings with SHA-256
│   ├── final_raw/        # the same with history from raw positions
│   ├── final_models/     # weights of the chosen model and of its raw-history version (3 seeds each)
│   ├── warnings_outcome/ # warnings by PET and by TTC on FIDRT and test A
│   ├── simulation/       # signal-hold scenarios: layout, tables, animations
│   ├── animation/        # animations of real scenes from test A
│   ├── neighbour_check/  # the chosen model without neighbours and with wrong ones; where the attention goes
│   ├── experiment_log.csv  # every experiment with its conclusion
│   └── ...               # figures and tables of the notebooks
├── scripts/
│   ├── make_windows.py, make_signal_features.py, make_neighbour_features.py   # data preparation
│   ├── train_model.py, run_experiments.py      # training (named experiments in configs/models.yaml)
│   ├── compare_experiments.py                  # the selection rule
│   ├── summarize_experiments.py                # all experiments next to the physics baselines
│   ├── evaluate_final.py                       # validation, and the tests once with --confirm-test
│   ├── evaluate_warnings.py                    # warnings on FI (horizon), FIDRT and test A
│   ├── check_neighbours.py                     # does the chosen model use its neighbours (validation)
│   ├── results_table.py                        # experiment log as a Markdown table
│   ├── ordinary_traffic_more.py                # simulation D with constant acceleration and the model's other trainings
│   └── make_pipeline_diagram.py, make_model_diagram.py   # diagrams in results/diagrams/
├── src/
│   ├── baselines/        # physics baselines
│   ├── conflicts/        # TTC and PET conflicts, comparison with annotations, warnings, live loop
│   ├── data/             # loading FLUID, windows and split, signal state, neighbours
│   ├── evaluation/       # metrics, subgroups, bootstrap intervals, saving predictions
│   ├── models/           # coordinate frames, MLP, sequence models and attention over neighbours
│   ├── simulation/       # TI layout, signal controller, driver model, closed loop with the signal hold, scenarios
│   ├── training/         # model inputs, training loop, early stopping, checkpoints
│   └── viz/              # shared chart style, model diagram, animations, figures of the warnings
├── tests/                # checks on cases with a known answer
└── requirements.txt
```

## Reproducing the results

**Quick check:** open [`notebooks/MPVI_projekat.ipynb`](notebooks/MPVI_projekat.ipynb) in Google Colab and choose *Runtime → Run all*. It downloads the code and the data, recomputes the final test from the saved weights and compares it with the recorded numbers, and reruns the simulation scenarios. Nothing is trained; downloading the data takes the longest.

**Everything, step by step:**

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
3. Run the checks: `python -m pytest tests` (103 tests; they need no data).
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
   python -m scripts.evaluate_warnings --part dev && python -m scripts.evaluate_warnings --part test_a fidrt   # warnings (+ --history raw, --equal-alarms)
   ```
   The arguments of the final evaluation are in `results/final/settings.json` (experiments, chosen model, code commit, SHA-256 of the weights). In a clone the test command refuses to run, because `results/final/` already records the single test.
5. **Without training:** `notebooks/09_results_for_reviewers.ipynb` downloads the data, rebuilds the windows and recomputes the chosen model's test numbers from its committed weights in `results/final_models/` (Colab: Runtime → Run all; it reads the `main` branch). The weights of the raw-history version are in the same folder; the other finalists need training to be recomputed.

6. **Warnings, live loop and simulation:** notebooks 10–16 use the committed weights of the chosen model. Notebook 15 measures the TI layout from the data if it is there and otherwise reads `results/simulation/ti_layout.json`, so the simulation also runs without the data (about 6 minutes on a laptop CPU).

In Google Colab, set `FLUID_DIR` to the data folder on Drive (the first cell of each notebook shows how).

## Documentation

| Document | Contents |
|---|---|
| [`docs/problem_definition.md`](docs/problem_definition.md) | Motivation, research questions, measurable goals and what was reached, scope, limitations |
| [`docs/related_work.md`](docs/related_work.md) | Conflict measures, trajectory prediction, red-light running and pedestrian signals, drone datasets; what is new here |
| [`docs/model.md`](docs/model.md) | The chosen model: inputs, layers, training |
| [`docs/warnings_outcome.md`](docs/warnings_outcome.md) | Warnings judged by what happened (PET), written before the numbers |
| [`docs/development_log.md`](docs/development_log.md) | How the project developed, corrections, what we learned |
| [`data/README.md`](data/README.md) | How to get the data and the problems found in it |
| [`docs/poster.pdf`](docs/poster.pdf) | Poster (A1) |

## Team

Safet Čomor, Emir Duvnjak, Denan Poturak, Hamza Hrnjić.

## References

1. Chen, Y. et al. (2025). *FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories.* arXiv:2509.00497. Data: https://doi.org/10.6084/m9.figshare.29974954
2. Treiber, M., Hennecke, A., Helbing, D. (2000). Congested traffic states in empirical observations and microscopic simulations. *Physical Review E*, 62(2), 1805–1824. https://doi.org/10.1103/PhysRevE.62.1805

All other references are in [`docs/related_work.md`](docs/related_work.md).
