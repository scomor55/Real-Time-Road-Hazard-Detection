# Problem definition

*Final version of 20.12.2026. First draft 5.12.2026; the goals and the scope were fixed then, the results were filled in after the single test on 18 December. The second measure of the warnings (post-encroachment time, PET) was added on 19 December. On 20 December the action layer of the original plan (holding the signal on a predicted red-light runner, tested in simulation) was added.*

## Motivation

Road traffic kills about **1.19 million people a year** worldwide, and road injuries are the leading cause of death for children and young adults aged 5–29 [1].
In Bosnia and Herzegovina, **222 people died** in 35,854 traffic accidents in 2024 [2].

Intersections are where the paths of road users cross. In the United States, roughly **one quarter of traffic fatalities and about half of all traffic injuries** are attributed to intersections [3].
Most of these crashes are preceded by a short moment in which two road users are on a collision course: a *traffic conflict*.
If such a moment can be recognised a few seconds in advance, a driver, a connected vehicle or the intersection itself could react.

The classic measure of a conflict is **time-to-collision (TTC)**: the time until two road users would collide if both kept their current speed and direction [4].
In the Swedish Traffic Conflict Technique, conflicts with TTC below 1.5 s were treated as serious at urban intersections [5], and 1.5 s is also the threshold used in FHWA's surrogate safety assessment of simulated traffic [6].
TTC from the current state, however, assumes straight lines at constant speed. At an intersection road users brake, turn and start from rest at a green light, so a warning based on the current state either comes late or raises many false alarms.

## Problem in one sentence

From the last 2 seconds of drone trajectories at a signalized intersection, predict where every road user will be in the next 5 seconds, use these predictions to warn about traffic conflicts earlier and with fewer false alarms than TTC from the current state, and let the intersection act on them: hold the signal on red when a vehicle is predicted to run the red light or a pedestrian is predicted to be still on the crossing when the cars get green.

## Research questions

1. **Prediction.** How accurately can a model trained on drone trajectories predict the position of road users 1–5 s ahead, compared with constant velocity and constant acceleration?
2. **Context.** Does information known at the moment of prediction, the signal state and the neighbouring road users, make the prediction better, and for which road users and manoeuvres (starting from rest, turning, two-wheelers, pedestrians)?
3. **Warning.** Do warnings computed from predicted trajectories come earlier, or with fewer false alarms, than warnings from TTC in the current state?
4. **Data.** How reliable are the trajectories and the conflict annotations of a public drone dataset for this task, and what has to be corrected before they can be used?
5. **Action.** Can the intersection use the predictions to protect cross traffic from a red-light runner, and a pedestrian who is late on the crossing, by holding all directions on red, and what does that cost the waiting traffic?

## Measurable goals and what was reached

All numbers are on moving motor vehicles unless stated; ADE = average position error over the first 3 s. Test A is TI recording 2, test B the FIDRT intersection, which no model saw in training. The chosen model is the GRU with attention over the 8 nearest road users.

| Goal | Measure | Result | Reached? |
|---|---|---|---|
| The learned model predicts better than physics | ADE with 95 % bootstrap intervals over 60 s blocks; miss rate (error above 2 m) at 3 s | Test A **0.880 m** against 1.246 m for constant acceleration with stop (−29 %), test B **0.811 m** against 1.071 m (−24 %); both intervals exclude 0. Miss rate at 3 s: 41 % against 53 % (A), 42 % against 53 % (B). Trained and measured on raw positions: −31 % and −23 % | Yes |
| Context helps where it should | ADE with and without neighbours and signal state, by subgroup | **Neighbours:** the largest single gain, 0.761 → 0.610 m on validation. **Signal state:** no gain on validation (0.609 m), 0.017 m better on test A, worse on test B. Subgroups (test A / B, chosen model against constant acceleration with stop): starting from rest 0.99 / 0.66 m against 1.15 / 0.79 m; left turns 0.99 / 0.81 m against 1.45 / 1.15 m; two-wheelers 1.01 / 0.94 m against 1.69 / 1.25 m; pedestrians (test B) 0.55 m against 1.33 m | Neighbours yes, signal state no |
| Warnings come early enough | Share of conflicts warned at least 2 s before they start, and median lead time | Constant velocity warns before 8 of 13 warnable conflicts on test A, median lead 0.75 s; the chosen model before 3–5 (3 seeds), median lead 0.2–0.5 s. No method warns 2 s ahead. **By PET on FIDRT**, with at most 200 false alarms per hour, the model warns 48 % of the conflicts at least 1 s ahead, constant velocity 19 % and constant acceleration with stop 14 % | No; by PET earlier than physics, but not 2 s |
| Warnings are usable | False alarms per hour; share of warnings about pairs that really came close | At the 2.5 s horizon constant velocity raises 23 false alarms per hour, the model 82–105. But **80 %** of the model's warnings are about pairs that came within 2 m in the next 5 s, against 40 % for constant velocity. **By PET on FIDRT**, at the horizon chosen on FI, the model raises 95 false alarms per hour and warns 70 % of the conflicts, constant velocity 115 and 53 %, constant acceleration with stop 102 and 65 % | Better than constant velocity by PET, but still too many false alarms for use |
| Fast enough for a live system | Time per frame of the whole loop, budget 100 ms at 10 frames per second | Median **5 ms**, slowest frame 40 ms on test A, one CPU thread; within budget up to 100 road users in view | Yes |
| The intersection acts on a predicted red-light runner | In a simulator on the TI layout: the runner flagged before its stop line; closest gap to cross traffic with and without the hold; hold time per hour in ordinary traffic | Runner flagged **5.1 s** before the line; without the hold the cars collide, with it they stay 28.7 m apart. False holds in ordinary traffic: **84 s per hour** with the model (mean of three trainings), 86 s with constant acceleration with stop, 221 s with constant velocity. A pedestrian still on the crossing when the cars get green is flagged 5 s before the green; without the hold the car hits them, with a 4.1 s hold it passes 6.1 m away | Yes, in simulation |

**Why the warning goals were not reached.** The reference conflicts are moments when TTC *under constant velocity* falls below 2 s on the actual trajectories. Constant velocity predicts exactly those moments; the model predicts what the drivers actually did, and in many of these moments they braked normally behind a queue or turned away in time. The model's warnings are more often about pairs that really came close, so the result says as much about the reference as about the methods (`notebooks/11_warnings_model.ipynb`, `notebooks/13_animation.ipynb`).

**The second measure.** For this reason the warnings were also judged by what actually happened: two road users cross the same spot at most 2 s apart (PET), with the same rule on the predicted paths. The definition was written before the numbers ([`warnings_outcome.md`](warnings_outcome.md), `notebooks/16_warnings_outcome.ipynb`). It stands next to the TTC-based result and does not replace it.

Every choice (model, settings, warning horizon, filter) was made on validation or on the development recordings; the trajectory errors of the learned models were measured on each test set once. The warnings on the test sets were evaluated afterwards, with the same weights.

## Answers

1. **Prediction.** The chosen model (GRU with attention over the 8 nearest neighbours) has a 29 % smaller error than the best physics on an unseen recording and 24 % smaller on an unseen intersection. Trained on one intersection only (FI), however, it was worse than physics on TI, where vehicles drive faster than anything in training.
2. **Context.** Neighbours helped most of all. The signal state helped on the known intersection with a correct signal record and did not carry over to a new one.
3. **Warning.** It depends on what counts as a conflict. By time-to-collision, which assumes constant velocity, the model warns worse than constant velocity. By what actually happened (two road users at the same spot within 2 s) it warns better than constant velocity on an unseen intersection, and earlier at the same number of false alarms. Its advantage over constant acceleration with stop is not shown by F1. No method is ready for use.
4. **Data.** Usable after corrections: the velocity columns are wrong for part of the tracks, most annotated conflicts could not be confirmed, the published positions contain 0.4 s of future, and the signal record is shifted in some periods.
5. **Action.** In simulation, yes: an all-red hold prevents the collision with a red-light runner and with a pedestrian late on the crossing. The cost is waiting time: in ordinary traffic the model holds the signal for nothing 84 s per hour (mean of three trainings), constant acceleration with stop 86 s and constant velocity 221 s. The hold works with good physics as well; it does not need the learned model. It has not been tried on real red-light running.

## Scope

**In scope**

- Drone trajectories of all three FLUID intersections [7]: the T-intersection TI (3 recordings, 78 min, 1,515 road users), the four-leg intersection FI (8 recordings, 170 min, 14,824 road users) and the four-leg intersection with right-turn lanes FIDRT (3 recordings, 57 min, 4,521 road users). Models are trained on TI and FI; FIDRT is a second test set (test B) on an intersection the models never see.
- Prediction at 10 Hz from 2 s of history to 5 s ahead, for all classes of road users.
- Our own definitions of reference conflicts on the trajectories (TTC and PET), and the evaluation of warnings against them.
- Models of increasing complexity: constant velocity, constant acceleration (with stop), MLP, GRU, LSTM, temporal CNN, models with signal state, models with the neighbours as a flat list or with attention.
- The warning loop as a live system would run it: a smoothing filter that uses only the past, and the time per frame.
- One action of the intersection: an all-red hold on a predicted red-light runner or a pedestrian predicted to be still on the crossing, tested in a simulator built on the TI layout with test cases of our own (`notebooks/15_signal_simulation.ipynb`).

**Out of scope (future work)**

- Detection and tracking of road users in video (for example with YOLO): we start from trajectories.
- Re-timing the whole signal plan or learning it (for example with reinforcement learning in SUMO); the project only adds an all-red hold to the existing plan.
- Conflict definitions based on the reaction of the driver (hard braking, swerving), and a check of the conflicts on video.

## Limitations

- **One city, one camera view.** All recordings come from intersections in one Chinese city [7]; behaviour and road layout in Bosnia and Herzegovina differ.
- **Few conflicts.** After cleaning, the test recording has 13 warnable conflicts at TTC < 2.0 s. Differences of one or two events are not meaningful. FIDRT has more: 437 by TTC and 195 by PET.
- **Camera coverage.** About half of the conflicts happen right after one of the road users enters the view, so no method could warn about them with this camera.
- **The first reference is itself TTC-based** and was not checked on video. It counts normal braking in queues as conflicts, which favours constant velocity, and 3 of the 13 test conflicts involve a "car" with a 13.7–17.6 m box, a tracking error.
- **PET has a blind spot too.** It measures what happened after the drivers reacted, so a danger avoided by early braking is not counted. It was not checked on video either.
- **Smoothed positions.** FLUID's published positions are smoothed with a centred filter and contain 0.4 s of the future. The models were therefore also trained and measured on raw positions, and a live system smooths with a filter that uses only the past (`notebooks/10_causal_smoothing.ipynb`).
- **Simulated action.** The signal hold is tested with simulated traffic (Intelligent Driver Model; the drivers do not react to the runner or the pedestrian themselves; pedestrians walk at a constant speed and ordinary traffic has none), not at a real intersection or on recordings of real red-light running.
- **New intersections.** Models trained on FI alone are worse than physics on TI; the chosen model is trained on TI and FI, and test B shows it does well on a third intersection, but one intersection is not a general proof.
- **Data problems.** FLUID's velocity columns are wrong for part of the tracks, boxes are larger than the vehicles, boxes are cut at the image border, and only 10 of 69 annotated conflicts match a TTC event. All of these are documented in [`data/README.md`](../data/README.md) and handled in the code.

## References

1. World Health Organization (2023). *Global status report on road safety 2023.* Geneva: WHO. https://www.who.int/publications/i/item/9789240086517
2. FENA (4.3.2025). *Traffic accidents in Bosnia and Herzegovina claim 222 lives in 2024* (report of BIHAMK). https://fena.ba/article/1617276/traffic-accidents-in-bosnia-and-herzegovina-claim-222-lives-in-2024 ; BIHAMK, *Informacija o saobraćajnim/prometnim nezgodama … u 2024. godini.* https://bihamk.ba/assets/files/1741082926-2024.pdf
3. Federal Highway Administration. *About Intersection Safety.* https://highways.dot.gov/safety/intersection-safety/about
4. Hayward, J. C. (1972). Near-miss determination through use of a scale of danger. *Highway Research Record*, 384, 24–34.
5. National Academies Press, report 22850, chapter on traffic conflicts and surrogate events (Swedish technique, serious conflicts at TTC < 1.5 s). https://www.nap.edu/read/22850/chapter/11 ; see also Laureshyn, A., Várhelyi, A. (2018). *The Swedish Traffic Conflict Technique: observer's manual.* Lund University. https://lup.lub.lu.se/search/files/51195704/TCT_Manual_2018.pdf
6. Gettman, D., Head, L. (2003). *Surrogate Safety Measures From Traffic Simulation Models.* FHWA-RD-03-050. Federal Highway Administration. https://www.fhwa.dot.gov/publications/research/safety/03050/07.cfm
7. Chen, Y., Wu, Z., Zheng, G., Wu, X., Xu, L., Tang, H., He, Z., Zeng, H. (2025). FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories. arXiv:2509.00497. Data: https://doi.org/10.6084/m9.figshare.29974954

Related work and what is new in this project: [`related_work.md`](related_work.md).
