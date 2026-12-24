# The chosen model

The chosen model is a **GRU with attention over the 8 nearest road users** (`gru_neighbours`, 311,140 parameters). From the last 2 s of one road user's movement and the current state of its neighbours it predicts the road user's positions for the next 5 s. It was chosen on validation by the rules written down before the experiments, and measured once on the two test sets: 0.880 m (test A) and 0.811 m (test B) average error over 3 s, against 1.246 m and 1.071 m for the best physics model.

![Block diagram of the chosen model](../results/diagrams/model.png)

*Drawn from the saved settings by `python -m scripts.make_model_diagram`.*

## Inputs

| Input | Shape | What it holds |
|---|---|---|
| History | 21 steps × 4 | The last 2 s (21 points at 10 Hz) in the road user's own frame: position (x, y) and the step from the previous point (dx, dy). Standardised with the mean and spread of the training windows. |
| Type | 8 | The road-user type as a one-hot vector (car, van, truck, bus, trailer, moped, tricycle, pedestrian). |
| Neighbours | 8 × 8 | The 8 nearest road users within 50 m at the moment of prediction: present or not, position relative to our road user (÷ 10 m), velocity over the last 0.5 s (÷ 5 m/s), both turned into our road user's frame, and the group (motor vehicle, two/three-wheeler, pedestrian). |

**The road user's own frame.** The origin is the road user's position "now", and the x axis points in its direction of motion over the last 1 s (over the whole 2 s if it moved less than 0.5 m; left unrotated if it still did not move). The same left turn then looks the same on every arm of every intersection. On 6 December an MLP in this frame was clearly better than in the global frame (0.807 m against 1.082 m on validation). The relative frame (the same origin, no rotation) was slightly better on validation (0.785 m), but only because it keeps the direction of the camera: trained on FI alone and measured on TI it reached 2.031 m, against 1.265 m in the road user's own frame (`notebooks/07_mlp.ipynb`). Every later model therefore kept the own frame. The predictions are turned back into the intersection's coordinates at the end.

Only what is known at the moment of prediction enters the model; columns that FLUID computes from the whole track (route, exit, turn) are refused by code (`src/data/fluid.py`, `tests/test_leakage.py`).

## Layers

1. **Encoder: GRU** (one layer, 128 units) over the 21 history steps. Its state after the last step ("now") is the encoding of the road user's movement (51,456 parameters).
2. **Attention over the neighbours.** Every neighbour's 8 features go through a small network (8 → 128 → 128, ReLU). The encoding of our road user is the query of a multi-head attention (4 heads, size 128) over the neighbours, which weighs how much each one matters for this road user. A learned **"nobody" entry** is always among the keys, so a road user with no neighbours still gets a defined summary, and absent neighbours are masked out (100,352 parameters).
3. **Head.** The encoding, the type and the neighbour summary (128 + 8 + 128 = 264 numbers) go through two fully connected layers of 256 units with ReLU, and a last layer returns all 50 future points (100 numbers) at once (159,332 parameters).

Predicting all 50 points at once, instead of one step after another, avoids errors piling up over the horizon and keeps the model fast.

## Training

| Setting | Value |
|---|---|
| Training data | 516,740 windows of all road users from TI recordings 1 and 3 and all FI recordings (first 80 % of each) |
| Loss | Average Euclidean distance between predicted and true positions over all 50 steps, in metres |
| Optimiser | Adam, learning rate 0.001, batch size 512 |
| Learning-rate schedule | Halved after 2 epochs without improvement on validation |
| Early stopping | After 6 epochs without a better validation ADE (3 s, moving motor vehicles); the weights of the best epoch are kept |
| Seeds | 3 (0, 1, 2); best epochs 22, 27 and 25, 18–23 minutes each on 6 CPU threads |
| Result reported | Mean of the 3 seeds; spread on validation 0.002 m |

## Why this model

Every step changed one thing against a named reference, with 3 seeds; a change counted only if the block-bootstrap interval of the difference excluded 0 (`results/experiment_log.csv`). Validation ADE over 3 s, moving motor vehicles:

| Model | Validation ADE (m) | What it showed |
|---|---|---|
| Constant acceleration with stop (best physics) | 1.032 | The reference to beat |
| MLP 2 × 256 with learning-rate schedule | 0.787 | A learned model in the road user's frame beats physics by a quarter |
| MLP + neighbours as a flat list | 0.758 | Neighbours help a little when simply appended |
| GRU / LSTM / temporal CNN | 0.761 / 0.761 / 0.767 | Reading the history step by step helps: the GRU is recognised better than the MLP (−0.026 m); LSTM and CNN are no better than the GRU |
| Flat encoder + attention over neighbours | 0.618 | The gain comes from the attention, not from the GRU |
| **GRU + attention over neighbours (chosen)** | **0.610** | The largest single gain: −0.151 m against the GRU alone |
| GRU + neighbours + signal state | 0.609 | Not recognised better: the signal state adds nothing measurable |
| Dropout 0.1; learning rate 3e-4 | 0.608; 0.614 | Neither recognised better, so the simpler model was kept |
| Three futures (winner takes all) | most likely 0.637; best of three 0.373 | One future predicts better; several are useful for warnings later |

**Checks that are not choices.** Trained on FI alone, the model is worse than physics on TI, because FI has hardly any fast traffic (0.9 % of moving motor-vehicle rows above 12 m/s, against 26 % at TI; `notebooks/14_data_overview.ipynb`); the chosen model is therefore trained on TI and FI together, and test B shows it carries over to a third intersection. Trained on raw positions, without the 0.4 s of future in FLUID's smoothed positions, it reaches 0.945 m and 0.875 m on the tests, still 31 % and 23 % better than physics on the same raw history.

## Speed and size

311,140 parameters, a 1.3 MB file per seed. On a laptop CPU the forward pass takes about 0.7 ms for a single window and about 0.02 ms per window in batches of 1,024. In the live loop of `notebooks/12_real_time.ipynb` the model is called once per frame for all road users at once, and the whole loop needs a median of 5 ms per frame.

## Files

| What | Where |
|---|---|
| Model code | `src/models/sequence.py` (`SequenceNet`, `NeighbourAttention`), `src/models/mlp.py` (`Head`), `src/models/build.py` |
| Inputs and frames | `src/training/data.py`, `src/models/frames.py`, `src/data/neighbours.py` |
| Training | `src/training/train.py`, `python -m scripts.train_model --experiment gru_neighbours` |
| Settings | `configs/models.yaml` (experiment `gru_neighbours`) |
| Weights of the tested model | `results/final_models/gru_neighbours/seed0.pt`, `seed1.pt`, `seed2.pt` (SHA-256 in `results/final/settings.json`) |
