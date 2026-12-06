import numpy as np
import pandas as pd
import torch

from src.models.frames import from_frame, frame_of, heading, to_frame
from src.models.mlp import MLP, ROAD_USER_TYPES, model_inputs, type_one_hot
from src.training.data import model_data
from src.training.train import Normaliser, Scaled, TrainConfig, euclidean_loss, fit, set_seed


def straight(direction_deg: float, speed: float = 10.0, steps: int = 21, start=(5.0, -3.0)) -> np.ndarray:
    """Positions (1, steps, 2) of a road user moving straight at 10 Hz."""
    a = np.deg2rad(direction_deg)
    t = np.arange(steps) / 10
    return (np.asarray(start) + speed * t[:, None] * np.array([np.cos(a), np.sin(a)]))[None]


def test_agent_frame_points_along_x():
    hist = straight(135.0)
    origin, angle = frame_of(hist, "agent")
    local = to_frame(hist, origin, angle)
    assert np.allclose(local[0, -1], 0)                 # "now" is the origin
    assert np.allclose(local[0, :, 1], 0, atol=1e-9)    # the whole history lies on the x axis
    assert np.all(local[0, :-1, 0] < 0)                 # behind the road user


def test_round_trip_and_distances():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(4, 7, 2)) * 20
    origin, angle = rng.normal(size=(4, 2)), rng.uniform(-np.pi, np.pi, 4)
    local = to_frame(pts, origin, angle)
    assert np.allclose(from_frame(local, origin, angle), pts)
    # a shift and a rotation do not change distances, so errors are the same in every frame
    assert np.allclose(np.linalg.norm(local[:, 1:] - local[:, :-1], axis=-1),
                       np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1))


def test_heading_when_standing_still():
    hist = np.repeat(np.array([[[3.0, 4.0]]]), 21, axis=1)   # never moved
    angle, known = heading(hist)
    assert angle[0] == 0 and not known[0]
    slow = straight(90.0, speed=0.4)                         # 0.4 m in 1 s, 0.8 m in 2 s
    angle, known = heading(slow)
    assert known[0] and np.isclose(angle[0], np.pi / 2)


def test_inputs_and_one_hot():
    hist = straight(0.0)
    meta = pd.DataFrame({"type": ["bus"]})
    d = model_data(meta, hist, straight(0.0, steps=50), "agent")
    assert d["x"].shape == (1, 20 * 2 + len(ROAD_USER_TYPES))   # "now" (always 0, 0) is left out
    assert d["n_position_columns"] == 40
    assert type_one_hot(["bus", "unknown"]).sum(1).tolist() == [1, 0]
    x_global, n = model_inputs(hist, ["car"], "global")
    assert n == 42


def test_euclidean_loss_is_distance():
    pred = torch.zeros(1, 1, 2)
    target = torch.tensor([[[3.0, 4.0]]])
    assert torch.isclose(euclidean_loss(pred, target), torch.tensor(5.0))


def small_fit(seed: int) -> torch.Tensor:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(256, 4)).astype(np.float32)
    y = np.repeat(x[:, None, :2], 3, axis=1).astype(np.float32)
    norm = Normaliser.fit(x, y, 4)
    set_seed(seed)
    model = Scaled(MLP(4, fut_steps=3, hidden=(8,)), norm)
    fit(model, x, y, x[:64], y[:64], TrainConfig(batch_size=32, max_epochs=3, patience=3, seed=seed), log=lambda *_: None)
    return torch.cat([p.flatten() for p in model.parameters()])


def test_same_seed_same_model():
    assert torch.equal(small_fit(0), small_fit(0))
    assert not torch.equal(small_fit(0), small_fit(1))
