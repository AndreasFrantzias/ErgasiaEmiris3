#!/usr/bin/env python3
"""Collects the Mean* lines of every results/<stage>/<name>.txt into grouped tables.

Writes results/summary.csv (one row per run and group: all, i_ = illumination, v_ = viewpoint)
and prints a compact table per stage.
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "results"
GROUPS = {"all": "", "illumination": "i_", "viewpoint": "v_"}
KEYS = [
    "MeanBeforeRecall@5", "MeanBeforeRecall@10", "MeanBeforeMAP@10",
    "MeanMatchesRecall@5", "MeanMatchesRecall@10", "MeanMatchesMAP@10",
    "MeanAfterRecall@5", "MeanAfterRecall@10", "MeanAfterMAP@10",
    "ValidHomographyRate", "AccurateHomographyRate5px", "MeanCornerErrorPx",
    "AverageCandidateTimeMs", "AverageVerificationTimeMs", "AverageTotalTimeMs",
]
SHORT = {  # columns of the printed table
    "MeanBeforeMAP@10": "mAP BoVW", "MeanMatchesMAP@10": "mAP match", "MeanAfterMAP@10": "mAP inl",
    "MeanAfterRecall@10": "R@10 inl", "ValidHomographyRate": "validH",
    "AccurateHomographyRate5px": "acc5px", "MeanCornerErrorPx": "cornerPx",
    "AverageCandidateTimeMs": "cand ms", "AverageVerificationTimeMs": "verif ms",
}


def parse(path):
    """{key: value} of the lines after the last query block (Mean* and timing lines)."""
    values = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^([iv]_)?([A-Za-z@0-9]+):\s*(\S+)$", line)
        if m and not line.startswith(("Query", "Candidates", "Before-", "After-")):
            v = m.group(3)
            values[(m.group(1) or "") + m.group(2)] = float("nan") if v == "NA" else float(v)
    return values


def sort_key(name):
    """Numeric part of the run name, so C20 < C50 < C100."""
    m = re.search(r"[\d.]+$", name)
    return float(m.group()) if m else 0.0


def main():
    if not ROOT.exists():
        sys.exit(f"no {ROOT}, run experiments/run_experiments.sh first")
    rows = []
    for stage_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for f in sorted(stage_dir.glob("*.txt"), key=lambda p: sort_key(p.stem)):
            vals = parse(f)
            for group, prefix in GROUPS.items():
                if group != "all" and prefix + "Queries" not in vals:
                    continue
                row = {"stage": stage_dir.name, "run": f.stem, "group": group,
                       "value": sort_key(f.stem)}
                row.update({k: vals.get(prefix + k, float("nan")) for k in KEYS})
                rows.append(row)

    out = ROOT / "summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "run", "group", "value"] + KEYS)
        w.writeheader()
        w.writerows(rows)

    for stage in dict.fromkeys(r["stage"] for r in rows):
        print(f"\n== {stage}")
        print(f"{'run':<16}{'group':<14}" + "".join(f"{s:>11}" for s in SHORT.values()))
        for r in (r for r in rows if r["stage"] == stage):
            print(f"{r['run']:<16}{r['group']:<14}" + "".join(f"{r[k]:>11.4g}" for k in SHORT))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
