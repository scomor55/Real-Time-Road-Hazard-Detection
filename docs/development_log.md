# Development log

How the project developed, what was decided when, and what we got wrong and corrected. Dates are from the experiment log (`results/experiment_log.csv`), the notebooks and the git history; the day-to-day record is in the git history and the pull requests.

## Phase 1 – data and baselines (until 6 December)

- **Data exploration** (`notebooks/fluid.ipynb`): FLUID's three intersections, classes of road users, signal timings, annotated conflicts.
- **Data problems found and handled** (`data/README.md`): the velocity columns are wrong for part of the tracks and are recomputed from positions; boxes are larger than the vehicles (0.3 m taken off per side); boxes are cut at the image border, which creates false conflicts in the first and last second of a track (trimmed); interpolated rows (`isReal == 0`, about 2 %) are marked.
- **Smoothed positions contain the future** (`notebooks/05_leakage_checks.ipynb`): the published positions are a centred Savitzky–Golay filter over 9 frames, so "now" uses detections up to 0.4 s later. Decision: keep developing on the published positions so that every step stays comparable, and report the final result also on raw positions.
- **Columns computed from the whole track** (route, exit, turn) are refused as model inputs by code (`tests/test_leakage.py`).
- **Split**: test A = TI recording 2, test B = FIDRT (never used in training); train and validation from TI recordings 1 and 3 and FI.
- **5 December**: first draft of the problem definition (research questions, measurable goals, scope).
- **6 December – physics baselines and the first learned model**: constant velocity and constant acceleration with stop, tuned on validation (CA + stop 1.02 m). An MLP in the road user's own frame is clearly better than in the global frame. The relative frame (no rotation) is slightly better on validation (0.785 m against 0.807 m), but falls apart on an unseen intersection (2.031 m against 1.265 m), so the own frame was kept. MLPs trained on FI alone are worse than physics on TI: models must see the intersection type.

## Phase 2 – reference conflicts and warnings (before 13 December)

- **Reference conflicts** (`notebooks/03_conflicts.ipynb`): TTC under constant velocity on footprints made of circles, on the actual trajectories; artifact pairs and passing pairs removed. On TI: 13 conflicts at TTC < 1.5 s, 52 at < 2.0 s. Only 10 of FLUID's 69 annotated conflicts match a TTC event.
- **Warning prototype** (`notebooks/04_warnings.ipynb`): predicted conflict time along predicted paths, warning episodes, matching to reference conflicts, false alarms per hour. The physics operating point on TI is a horizon of 2.5 s.

## Phase 3 – choosing the model (9–18 December)

- **9 December**: the protocol was written down before the experiments: every experiment changes one thing against a named reference, 3 seeds, a change counts only if its block-bootstrap interval excludes 0. MLP training recipe (learning-rate schedule); signal state and neighbours as a flat list; first GRU.
- **10 December**: CNN and LSTM instead of the GRU (no better); attention over the 8 nearest neighbours (`gru_neighbours`), the largest single gain (0.761 → 0.610 m); controls with a flat encoder instead of the GRU (0.618 m with the same attention) show that the gain comes from the attention over neighbours, not from the GRU.
- **11 December**: signal state on top of neighbours (not recognised better); models trained on FI only fail the unseen-intersection check; three futures make the most likely one worse. The rules for reading the test were written before the test and before the last validation results (README, "How the test will be read").
- **17–18 December**: dropout and a lower learning rate (neither recognised better). **`gru_neighbours` was chosen**, the SHA-256 of its weights committed, and test A and test B were measured once: 0.880 m and 0.811 m against 1.246 m and 1.071 m for CA + stop. The same model trained on raw positions: 0.945 m and 0.875 m.

## Phase 4 – from a model to a live system (19 December)

- **Causal smoothing** (`notebooks/10_causal_smoothing.ipynb`): a filter that uses only the past (Holt, α 0.6, β 0.1), chosen on TI validation; it recovers about 40–45 % of the accuracy lost without the look-ahead.
- **Warnings from the chosen model** (`notebooks/11_warnings_model.ipynb`): fewer reference conflicts warned than with constant velocity, but 80 % of the model's warnings concern pairs that really came within 2 m, against 40 %.
- **Real time** (`notebooks/12_real_time.ipynb`): the whole loop frame by frame, 5 ms median per frame; the pair check was made about 3 times faster with the same result.
- **Animation** (`notebooks/13_animation.ipynb`): two real scenes that show why the model and the TTC reference disagree.
- **Warnings judged by what happened** (`docs/warnings_outcome.md`, `notebooks/16_warnings_outcome.ipynb`): a second measure, PET of at most 2 s, written down before its numbers and after notebook 11. On FIDRT the model is better than constant velocity (F1 0.68 against 0.55); better than constant acceleration with stop (0.64) is not shown. The TTC-based evaluation repeated on FIDRT gives the same picture as test A: 71–86 of 437 conflicts warned, constant velocity 145.
- **Documentation**: pipeline diagram, tests on GitHub Actions, final problem definition, related work, poster draft.

## Phase 5 – from a warning to an action (20 December)

- The plan of October had three layers: conflicts, prediction, and an action of the intersection on a prediction ("extend the red for the conflicting direction"). The first draft of the problem definition had moved signal changes out of scope; on 20 December the team brought the action layer back.
- **Simulator on the TI layout** (`src/simulation/`, `notebooks/15_signal_simulation.ipynb`): lanes, stop lines and the signal plan measured from the TI development recordings; vehicles with the Intelligent Driver Model; the live loop of notebook 12 as the "camera"; an all-red hold while a red-light runner is predicted.
- **Test cases of our own** instead of the recordings used for training and testing: a red-light runner, a driver braking for yellow, a dilemma-zone entry, and ten minutes of ordinary traffic. The hold turns a collision into a 28.7 m gap; in ordinary traffic the model holds for nothing 84 s per hour (mean of three trainings), constant acceleration with stop 86 s, constant velocity 221 s: the hold does not need the learned model.
- **Scenario E, a pedestrian late on the crossing:** crosswalks over both arms of the main road, pedestrians on the signal groups measured from the data (green with the side road), and the same hold while a pedestrian is predicted in a lane that is about to get green. A pedestrian who steps on the 21 m crossing with 10 s of green left would be hit at about 43 km/h; the hold of 4.1 s keeps the car 6.1 m away.

## Corrections

What we stated or did wrong, and how it was found:

| What | Corrected | How it was found |
|---|---|---|
| "Raw positions give 5–7 times more false alarms" (project diary, 6 December) compared warnings at different horizons. At the same horizon the factor is about 1.5 for constant velocity from 0.5 s, and about 7 only for velocity from the last frame. | 19 December, `notebooks/10_causal_smoothing.ipynb` | Comparing all sources at one fixed horizon |
| Conflicts at the start and end of tracks were first taken as real; they come from boxes cut at the image border. | Phase 1, edge trim of 1 s | Conflicts piled up at the edge of the image |
| `match_warnings` selected columns instead of rows when there was no warning at all. | 19 December, with a test | Running warnings for a model with no warnings in a short recording |
| `requirements.txt` was missing scipy, so a clean install failed. | 19 December | Installing from scratch, as GitHub Actions does |
| Three of the 13 test conflicts involve a "car" with a 13.7–17.6 m box (tracking error). Not corrected in the evaluation, because the rules were fixed before the test; reported as a limitation. | 19 December, `notebooks/13_animation.ipynb` | Looking at the scenes one by one |

## What we learned

- **Look at the data before trusting it.** Most of the time that changed results went into problems of the data (smoothing, velocities, boxes, annotations), not into models.
- **Write the rule before seeing the result.** Rules for choosing the model and reading the test were committed first, which kept negative results (signal state, FI-only models, the warning goals) in the report.
- **A metric is only as good as its reference.** The model is better at predicting, but the TTC reference rewards constant velocity; looking at individual scenes showed why.
- **A strong baseline is half of the work.** Tuned physics baselines (velocity period, stop rule) were much harder to beat than default ones.
