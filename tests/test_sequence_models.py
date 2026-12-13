import numpy as np
import pandas as pd
import pytest
import torch

from src.data.neighbours import FEATURE_NAMES, neighbour_features, track_velocities
from src.models.build import build_net
from src.models.sequence import CausalConv
from src.training.data import model_data, neighbour_inputs, sequence_inputs
from src.training.train import Normaliser, Scaled, predict, predict_modes, winner_takes_all_loss


def straight(direction_deg: float, speed: float = 10.0, steps: int = 21, start=(5.0, -3.0)) -> np.ndarray:
    a = np.deg2rad(direction_deg)
    t = np.arange(steps) / 10
    return (np.asarray(start) + speed * t[:, None] * np.array([np.cos(a), np.sin(a)]))[None]


def windows_with_context(n: int = 6, k: int = 3):
    rng = np.random.default_rng(0)
    hist = np.concatenate([straight(rng.uniform(0, 360)) for _ in range(n)])
    fut = np.concatenate([straight(0.0, steps=50) for _ in range(n)])
    meta = pd.DataFrame({"type": ["car"] * n})
    signal = rng.integers(0, 2, size=(n, 11)).astype(np.float32)
    nb = np.zeros((n, k, len(FEATURE_NAMES)), np.float32)
    nb[:, 0] = [1, 10, 0, 1, 0, 1, 0, 0]          # one neighbour per window
    return meta, hist, fut, signal, nb


@pytest.mark.parametrize("model", ["gru", "lstm", "cnn", "transformer", "flat"])
@pytest.mark.parametrize("modes", [1, 3])
def test_sequence_models_shapes(model, modes):
    meta, hist, fut, signal, nb = windows_with_context()
    d = model_data(meta, hist, fut, "agent", model=model, signal=signal, neighbours=nb)
    assert d["layout"]["seq_shape"] == [21, 4]
    assert d["layout"]["n_static"] == 8 + 11
    assert d["x"].shape[1] == 21 * 4 + 8 + 11 + 3 * len(FEATURE_NAMES)
    assert d["scaled"][: 21 * 4].all() and not d["scaled"][21 * 4:].any()
    settings = {"model": model, "hidden": [16], "dropout": 0.1, "modes": modes, "n_inputs": d["x"].shape[1],
                "fut_steps": 50, "layout": d["layout"], "size": 16, "layers": 2, "heads": 2}
    model_ = Scaled(build_net(settings), Normaliser.fit(d["x"], d["y"], d["scaled"]))
    trajs, probs = predict_modes(model_, d["x"])
    assert trajs.shape == (6, modes, 50, 2) and np.allclose(probs.sum(1), 1)
    assert predict(model_, d["x"]).shape == (6, 50, 2)


def test_mlp_inputs_unchanged():
    meta, hist, fut, signal, _ = windows_with_context()
    d = model_data(meta, hist, fut, "agent")
    assert d["x"].shape[1] == 40 + 8 and d["scaled"].sum() == 40
    d = model_data(meta, hist, fut, "agent", signal=signal)
    assert d["x"].shape[1] == 40 + 8 + 11 and np.array_equal(d["x"][:, -11:], signal)


def test_causal_conv_does_not_look_ahead():
    conv = CausalConv(2, 3, kernel=3, dilation=2)
    x = torch.randn(1, 2, 10)
    y = x.clone()
    y[:, :, 6:] += 5                                   # change only steps 6..9
    assert torch.allclose(conv(x)[:, :, :6], conv(y)[:, :, :6])
    assert not torch.allclose(conv(x)[:, :, 6:], conv(y)[:, :, 6:])


def test_sequence_inputs_displacement():
    seq = sequence_inputs(straight(0.0, speed=10.0))
    assert np.allclose(seq[0, 0, 2:], 0)               # first step has no earlier point
    assert np.allclose(seq[0, 1:, 2], 1.0) and np.allclose(seq[0, 1:, 3], 0)


def test_normaliser_constant_column():
    x = np.c_[np.zeros(10), np.arange(10.0)].astype(np.float32)   # first column constant (the point "now")
    norm = Normaliser.fit(x, np.zeros((10, 2, 2), np.float32), 2)
    assert norm.x_std[0] == 1.0 and np.isfinite(norm.inputs(x)).all()


def test_winner_takes_all_trains_only_the_closest():
    target = torch.zeros(1, 4, 2)
    trajs = torch.stack([torch.full((4, 2), 1.0), torch.full((4, 2), 5.0)])[None].requires_grad_()
    logits = torch.zeros(1, 2, requires_grad=True)
    loss = winner_takes_all_loss(trajs, logits, target)
    loss.backward()
    assert trajs.grad[0, 1].abs().sum() == 0 and trajs.grad[0, 0].abs().sum() > 0
    assert logits.grad[0, 0] < 0                         # the score of the closest future goes up


def tiny_traj():
    """Three road users in one recording: A drives along x, B stands 5 m ahead of A, C is 80 m away."""
    rows = []
    for f in range(1, 21):
        rows.append(("R", f, "R/A", "car", 0.0 + (f - 1), 0.0))
        rows.append(("R", f, "R/B", "pedestrian", 25.0, 0.0))
        rows.append(("R", f, "R/C", "car", 100.0, 0.0))
    return pd.DataFrame(rows, columns=["recording", "frame", "track_uid", "type", "cx_m", "cy_m"])


def test_neighbour_features_nearest_and_past_only():
    traj = tiny_traj()
    windows = pd.DataFrame({"recording": ["R"], "frame": [20], "track_uid": ["R/A"]})
    f = neighbour_features(windows, traj, k=2, radius_m=50.0)
    assert f.shape == (1, 2, len(FEATURE_NAMES))
    assert f[0, 0, 0] == 1 and f[0, 1, 0] == 0          # B is within 50 m, C is not
    assert np.allclose(f[0, 0, 1:3], [25, 0]) and f[0, 0, 7] == 1   # B's position, pedestrian
    # changing what happens after frame 20 does not change the features
    later = pd.concat([traj, pd.DataFrame([("R", 21, "R/B", "pedestrian", 0.0, 0.0)], columns=traj.columns)])
    assert np.array_equal(neighbour_features(windows, later, k=2, radius_m=50.0), f)


def test_track_velocities_from_the_past():
    traj = tiny_traj().sort_values(["track_uid", "frame"]).reset_index(drop=True)
    v = track_velocities(traj, lag=5)
    a = (traj["track_uid"] == "R/A").to_numpy()
    assert np.allclose(v[a][0], 0)                      # first frame: no earlier point
    assert np.allclose(v[a][10:, 0], 10.0)              # 1 m per frame at 10 Hz


def test_neighbour_inputs_in_agent_frame():
    hist = straight(90.0)                               # driving north
    nb = np.zeros((1, 1, len(FEATURE_NAMES)), np.float32)
    now = hist[0, -1]
    nb[0, 0, :5] = [1, now[0], now[1] + 20, 0, 5]        # 20 m ahead, driving north at 5 m/s
    out = neighbour_inputs(nb, hist, np.array([np.pi / 2]))
    assert np.allclose(out[0, 0, 1:5], [2.0, 0.0, 1.0, 0.0], atol=1e-6)   # ahead on our x axis
