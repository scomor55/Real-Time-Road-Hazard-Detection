"""Train several experiments one after another, with a pause in between (a laptop has to cool down).

Usage (from the repository root):
    python -m scripts.run_experiments mlp_plateau mlp_wide gru
    python -m scripts.run_experiments gru mlp_wide --train-on FI     # unseen-intersection check

Environment: ``TRAIN_THREADS`` (default 6), ``TRAIN_PAUSE_S`` (between seeds, default 20 s),
``EXPERIMENT_PAUSE_S`` (between experiments, default 60 s). An experiment whose
results file already exists is skipped (``--again`` retrains it).
"""

import argparse
import os
import time

from scripts.train_model import PROTOCOLS, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--train-on", nargs="+", choices=["TI", "FI"])
    parser.add_argument("--again", action="store_true", help="retrain even if results exist")
    args = parser.parse_args()
    pause_s = float(os.environ.get("EXPERIMENT_PAUSE_S", 60))
    results_dir = PROTOCOLS["split-val"][0]
    for k, name in enumerate(args.experiments):
        out = results_dir / (name + ("_only-" + "-".join(args.train_on) if args.train_on else "") + ".json")
        if out.exists() and not args.again:
            print(f"skip {name}: {out.name} exists", flush=True)
            continue
        if k:
            time.sleep(pause_s)
        start = time.time()
        print(f"=== {name} ({time.strftime('%H:%M')})", flush=True)
        run(experiment=name, train_on=args.train_on, log=lambda *a: print(*a, flush=True))
        print(f"=== {name} done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
