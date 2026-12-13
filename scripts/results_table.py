"""Markdown table of the experiment log, for the README and reports.

Usage (from the repository root):
    python -m scripts.results_table                 # all rows
    python -m scripts.results_table --validation "TI + FI"
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def table(log: pd.DataFrame) -> str:
    """One markdown row per experiment: ADE with its spread over seeds, miss rate, conclusion."""
    def ade(r):
        if pd.isna(r["val_ADE_3s_m"]):
            return ""
        return f"{r['val_ADE_3s_m']:.3f}" + ("" if pd.isna(r["spread_m"]) else f" ± {r['spread_m']:.3f}")
    rows = ["| Date | Who | Change | Validation | ADE up to 3 s (m) | Miss at 3 s | Conclusion |", "|---|---|---|---|---|---|---|"]
    for _, r in log.iterrows():
        miss = "" if pd.isna(r["val_miss_3s_%"]) else f"{r['val_miss_3s_%']:.1f} %"
        rows.append(f"| {r['date']} | {r['who']} | {r['change']} | {'' if pd.isna(r['validation']) else r['validation']} "
                    f"| {ade(r)} | {miss} | {'' if pd.isna(r['conclusion']) else r['conclusion']} |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validation", help="only rows measured on this validation (e.g. 'TI + FI')")
    args = parser.parse_args()
    log = pd.read_csv(ROOT / "results" / "experiment_log.csv")
    if args.validation:
        log = log[log["validation"] == args.validation]
    print(table(log))


if __name__ == "__main__":
    main()
