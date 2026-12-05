"""Build the windows for all recordings and save them in the shared format.

Usage (from the repository root):
    python -m scripts.make_windows            # uses configs/data.yaml and FLUID_DIR or data/FLUID
"""

import os
import re
from pathlib import Path

import yaml

from src.data.fluid import find_files, load_trajectories
from src.data.windows import WindowConfig, build_windows, save_windows, window_arrays

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = WindowConfig.from_dict(yaml.safe_load(open(ROOT / "configs" / "data.yaml")))
    data_dir = Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID"))
    files = [p for p in find_files(data_dir, "*_Traj.csv") if re.match(r"^\d{8}_", p.name)]
    windows, positions = build_windows(load_trajectories(files), cfg)
    hist, fut = window_arrays(windows, positions, cfg)
    out = ROOT / "data" / "processed" / "windows"
    save_windows(out, windows, hist, fut)
    print(windows["split"].value_counts().to_dict(), "->", out.with_suffix(".npz"))


if __name__ == "__main__":
    main()
