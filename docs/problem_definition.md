# Problem definition (draft)

*Status: draft of 5.12.2026. Numbers marked "so far" come from the current notebooks and will be updated with the final results.*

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

From the last 2 seconds of drone trajectories at a signalized intersection, predict where every road user will be in the next 5 seconds, and use these predictions to warn about traffic conflicts earlier and with fewer false alarms than TTC from the current state.

## Research questions

1. **Prediction.** How accurately can a model trained on drone trajectories predict the position of road users 1–5 s ahead, compared with constant velocity and constant acceleration?
2. **Context.** Does information known at the moment of prediction, the signal state and the neighbouring road users, make the prediction better, and for which road users and manoeuvres (starting from rest, turning, two-wheelers, pedestrians)?
3. **Warning.** Do warnings computed from predicted trajectories come earlier, or with fewer false alarms, than warnings from TTC in the current state?
4. **Data.** How reliable are the trajectories and the conflict annotations of a public drone dataset for this task, and what has to be corrected before they can be used?

## Measurable goals

| Goal | Measure | Baseline so far (test A, TI recording 2) |
|---|---|---|
| The learned model predicts better than physics | Average error up to 3 s (ADE) on moving motor vehicles, with bootstrap confidence intervals; miss rate (error above 2 m) at 3 s | Constant velocity 1.58 m, constant acceleration 1.57 m, constant acceleration with stop 1.25 m; miss rate at 3 s 73 %, 67 % and 53 %. Test B (FIDRT): 1.56, 1.25 and 1.07 m |
| Context helps where it should | Error for vehicles starting from rest and for turning vehicles, with and without signal state and neighbours | to be measured |
| Warnings come early enough | Share of conflicts warned at least 2 s before they start, and median lead time | Constant velocity: median lead under 1 s, no conflict warned 2 s ahead |
| Warnings are usable | False alarms per hour at the same share of detected conflicts | Constant velocity: 8–9 of 13 warnable conflicts at 23–50 false alarms per hour |

Every choice (model, settings, warning horizon) is made on the validation or development recordings; each test set is measured once.

## Scope

**In scope**

- Drone trajectories of all three FLUID intersections [7]: the T-intersection TI (3 recordings, 78 min, 1,515 road users), the four-leg intersection FI (8 recordings, 170 min, 14,824 road users) and the four-leg intersection with right-turn lanes FIDRT (3 recordings, 57 min, 4,521 road users). Models are trained on TI and FI; FIDRT is a second test set (test B) on an intersection the models never see.
- Prediction at 10 Hz from 2 s of history to 5 s ahead, for all classes of road users.
- Our own definition of reference conflicts on the trajectories, and the evaluation of warnings against it.
- Models of increasing complexity: constant velocity, constant acceleration, MLP, GRU, GRU with signal state, GRU with neighbours.

**Out of scope (future work)**

- Detection and tracking of road users in video (for example with YOLO): we start from trajectories.
- Changing the signal plan, for example in a SUMO simulation.
- A real-time demo application.

## Limitations known so far

- **One city, one camera view.** All recordings come from intersections in one Chinese city [7]; behaviour and road layout in Bosnia and Herzegovina differ.
- **Few conflicts.** After cleaning, the T-intersection has 13 conflicts with TTC < 1.5 s and 52 with TTC < 2.0 s. Differences of one or two events are not meaningful.
- **Camera coverage.** About half of the conflicts happen right after one of the road users enters the view, so no method could warn about them with this camera.
- **The reference is itself TTC-based.** Reference conflicts are defined with TTC on the actual trajectories; they have not been checked on video yet.
- **Data problems.** FLUID's velocity columns are wrong for part of the tracks, boxes are larger than the vehicles, boxes are cut at the image border, and many annotated conflicts look like tracking errors. All of these are documented in [`data/README.md`](../data/README.md) and handled in the code.

## References

1. World Health Organization (2023). *Global status report on road safety 2023.* Geneva: WHO. https://www.who.int/publications/i/item/9789240086517
2. FENA (4.3.2025). *Traffic accidents in Bosnia and Herzegovina claim 222 lives in 2024* (report of BIHAMK). https://fena.ba/article/1617276/traffic-accidents-in-bosnia-and-herzegovina-claim-222-lives-in-2024 ; BIHAMK, *Informacija o saobraćajnim/prometnim nezgodama … u 2024. godini.* https://bihamk.ba/assets/files/1741082926-2024.pdf
3. Federal Highway Administration. *About Intersection Safety.* https://highways.dot.gov/safety/intersection-safety/about
4. Hayward, J. C. (1972). Near-miss determination through use of a scale of danger. *Highway Research Record*, 384, 24–34.
5. National Academies Press, report 22850, chapter on traffic conflicts and surrogate events (Swedish technique, serious conflicts at TTC < 1.5 s). https://www.nap.edu/read/22850/chapter/11 ; see also Laureshyn, A., Várhelyi, A. (2018). *The Swedish Traffic Conflict Technique: observer's manual.* Lund University. https://lup.lub.lu.se/search/files/51195704/TCT_Manual_2018.pdf
6. Gettman, D., Head, L. (2003). *Surrogate Safety Measures From Traffic Simulation Models.* FHWA-RD-03-050. Federal Highway Administration. https://www.fhwa.dot.gov/publications/research/safety/03050/07.cfm
7. Chen, Y., Wu, Z., Zheng, G., Wu, X., Xu, L., Tang, H., He, Z., Zeng, H. (2025). FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories. arXiv:2509.00497. Data: https://doi.org/10.6084/m9.figshare.29974954
