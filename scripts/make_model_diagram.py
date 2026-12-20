"""Draw the block diagram of the chosen model from its saved settings.

    python -m scripts.make_model_diagram

Writes results/diagrams/model.png (used in docs/model.md and on the poster).
"""

import json
from pathlib import Path

from src.viz.architecture import draw_architecture
from src.viz.style import apply_style, save

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "results" / "final_models" / "gru_neighbours" / "settings.json"


def main() -> None:
    apply_style()
    settings = json.loads(SETTINGS.read_text())
    fig = draw_architecture(settings, title="Chosen model: GRU with attention over the 8 nearest road users")
    path = save(fig, ROOT / "results" / "diagrams", "model")
    print("wrote", path)


if __name__ == "__main__":
    main()
