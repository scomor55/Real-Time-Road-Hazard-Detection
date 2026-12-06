# Data

This project uses the **FLUID** dataset (Chen et al., 2025), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
https://doi.org/10.6084/m9.figshare.29974954

Data files are **not** stored in this repository.

## Setup

1. Download the CSV files from Figshare.
2. Put them in `data/FLUID/` (create the folder if needed):

```
data/FLUID/
├── 20250529_video-1_Traj.csv     # trajectories (one file per recording)
├── 20250529_video-1_Route.csv    # route and signal state per motor vehicle
├── 20250529_video-1_signal.csv   # signal timings
├── ...                           # same three files for every recording
└── TI_conflict.csv               # annotated conflicts (one file per intersection)
```

Files with an intersection prefix and `_Traj` in the name
(e.g. `TI_20250529_video-1_Traj.csv`) are drone flight logs, not trajectories.
They can stay in the folder; the code ignores them.

## Known problems in the data

Found while building the project; details in `notebooks/fluid.ipynb` and `notebooks/03_conflicts.ipynb`.

| Problem | Size | What we do |
|---|---|---|
| `vx`, `vy`, `yaw` (and `course`) point in another direction than the actual motion | about 1 % of moving rows; 35–66 tracks per recording, 14–19 of them entirely | **Never use these columns as model inputs.** Compute velocity and heading from positions |
| `ax`, `ay` (FLUID's acceleration) point against the acceleration measured from positions | 7.5 % of rows with clear acceleration differ by more than 90° (`notebooks/05_leakage_checks.ipynb`) | Same as `vx`, `vy`: never model inputs |
| Boxes are larger than the vehicles (median car box 5.2 x 2.5 m) | all tracks | Remove 0.3 m from every side for geometry (footprints, distances) |
| Footprints of two tracks overlap by more than 0.3 m | 5–22 pairs per recording | Treat as tracking errors (one vehicle tracked twice, truck and trailer as two tracks) |
| Position jumps give speeds above 25 m/s (90 km/h) | a few tracks | Drop those rows |
| Boxes are cut by the image border when road users enter or leave the view: the centre seems to brake hard in the last frames | every track that crosses the border; without the trim there would be 25 instead of 13 conflicts at TTC < 1.5 s | Drop the first and last second of every track for conflicts; windows whose future reaches the end of a track are affected too |
| Annotated conflicts (`TI_conflict.csv`) | 37 of 69 have TTC <= 0.1 s | Not used as reference; we compute our own conflicts |
| Signal timing in recording 3 is shifted in some periods | 53 of 59 red-light entries come in 5 bursts | Exclude those periods when signal state is used |
| `exit_direction`, `overall_direction`, `turn`, `*_Route.csv` | computed from the whole track | Never use as model inputs (they contain the future). The list is `FORBIDDEN_INPUT_COLUMNS` in `src/data/fluid.py`; every function that builds model inputs calls `check_model_inputs`. `entry_direction` is allowed: it describes where the track starts |
| Positions in metres (`cx_m`, `cy_m`) come from the smoothed centre, and the smoothing is a centred Savitzky–Golay filter over 9 frames | every row: the position at t uses raw detections up to 0.4 s later (37 % of its weight) | Measured in `notebooks/05_leakage_checks.ipynb`. Development uses the smoothed positions so that all steps stay comparable; final results are also reported with raw history (`add_raw_positions`), which is what a live system would see. On raw history CV from the last frame is 34 % worse |

## Running elsewhere

Scripts and notebooks read the folder from the `FLUID_DIR` environment variable
and fall back to `data/FLUID/`. In Google Colab:

```python
import os
os.environ["FLUID_DIR"] = "/content/drive/MyDrive/<path>/data/FLUID"
```
