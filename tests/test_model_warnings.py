"""Checks of the model predictions used in the warning loop (with the committed weights of the chosen model)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.conflicts.model_warnings import eligible_rows, model_predictions
from src.conflicts.warnings import WarningConfig, add_history_columns

CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "final_models" / "gru_neighbours" / "seed0.pt"


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="weights of the chosen model are not in this clone")
def test_predictions_only_for_road_users_with_history():
    frames = np.arange(60)
    rows = []
    for uid, (y, vx) in enumerate([(0.0, 8.0), (3.5, -6.0), (20.0, 0.0)], start=1):
        rows.append(pd.DataFrame({"recording": "TI/r", "track_uid": f"TI/r/{uid}", "id": uid, "type": "car",
                                  "frame": frames, "cx_m": vx * frames / 10, "cy_m": y}))
    traj = pd.concat(rows, ignore_index=True)
    agents = add_history_columns(traj.assign(length=4.5, width=1.8), WarningConfig())
    pred = model_predictions(agents, traj, CHECKPOINT)
    ok = np.zeros(len(agents), bool)
    ok[eligible_rows(agents)] = True
    assert pred.shape == (len(agents), 50, 2)
    assert np.isfinite(pred[ok]).all() and np.isnan(pred[~ok]).all()
    # a car driving straight at 8 m/s is predicted to keep going in its direction
    first = agents.index[(agents["id"] == 1) & ok][0]
    assert pred[first, -1, 0] > agents.loc[first, "cx_m"] + 10
