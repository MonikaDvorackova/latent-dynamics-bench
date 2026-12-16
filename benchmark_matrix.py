"""Reproduce the synthetic dynamics matrix and its per-seed artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from statistics import fmean

from main import run

TRAINING_SEEDS = (2026, 2027, 2028, 2029, 2030)
EVALUATION_SEEDS = tuple(range(20))
HORIZONS = (15, 30, 60, 120)


def matrix(training_seeds=TRAINING_SEEDS, evaluation_seeds=EVALUATION_SEEDS,
           horizons=HORIZONS):
    training_seeds, evaluation_seeds, horizons = map(tuple, (
        training_seeds, evaluation_seeds, horizons))
    if not all((training_seeds, evaluation_seeds, horizons)):
        raise ValueError("matrix axes must be nonempty")
    if len(set(training_seeds)) != len(training_seeds) or len(set(evaluation_seeds)) != len(evaluation_seeds) or len(set(horizons)) != len(horizons):
        raise ValueError("matrix axes must not contain duplicates")
    if set(training_seeds) & set(evaluation_seeds):
        raise ValueError("training and evaluation seeds must be disjoint")
    if any(h <= 0 for h in horizons):
        raise ValueError("horizons must be positive")
    rows = []
    for train in training_seeds:
        for horizon in horizons:
            result = run(list(evaluation_seeds), train, horizon)
            rows.extend(dict(training_seed=train, **episode)
                        for episode in result["episodes"])
    summaries = []
    for horizon in horizons:
        subset = [r for r in rows if r["horizon"] == horizon]
        m = fmean(r["rollout_rmse"] for r in subset)
        b = fmean(r["persistence_baseline_rmse"] for r in subset)
        summaries.append(dict(horizon=horizon, matrix_cells=len(subset),
            mean_model_rmse=m, mean_persistence_rmse=b,
            paired_model_wins=sum(r["rollout_rmse"] < r["persistence_baseline_rmse"] for r in subset)))
    return {
        "config": {"training_seeds": training_seeds, "evaluation_seeds": evaluation_seeds,
                   "horizons": horizons},
        "provenance": {"main_py_sha256": hashlib.sha256(Path(__file__).with_name("main.py").read_bytes()).hexdigest(),
                       "python": platform.python_version()},
        "summary": summaries,
        "rows": rows,
        "limitations": [
            "Synthetic one-dimensional linear system; no real environment or neural latent model.",
            "Evaluation trajectories are reused across training seeds and nested across horizons. Matrix cells are not independent replicates.",
            "Means describe this fixed grid; no inferential confidence intervals or claims about generalization."
        ],
    }


def svg(summaries):
    # Log scale keeps the model and persistence errors readable on the same axis.
    values = [r[k] for r in summaries for k in ("mean_model_rmse", "mean_persistence_rmse")]
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("log-scale graph requires positive finite means")
    lo = math.floor(math.log10(min(values)))
    hi = max(lo + 1, math.ceil(math.log10(max(values))))
    def y(v):
        return 300 - (math.log10(v) - lo) / (hi - lo) * 215
    def x(i):
        return 125 + i * 570 / max(1, len(summaries)-1)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="395" viewBox="0 0 800 395">',
             '<rect width="800" height="395" fill="white"/>',
             '<g font-family="sans-serif" fill="#222" font-size="13">',
             '<text x="400" y="28" text-anchor="middle" font-size="18" font-weight="bold">Synthetic rollout error by horizon</text>',
             '<text x="400" y="49" text-anchor="middle">Mean per-trajectory RMSE · logarithmic scale</text>']
    for power in range(lo, hi+1):
        yy=y(10**power)
        parts.append(f'<path d="M75 {yy:.2f}H735" stroke="#ddd"/><text x="65" y="{yy+4:.2f}" text-anchor="end">{10**power:g}</text>')
    for i,r in enumerate(summaries):
        parts.append(f'<text x="{x(i):.2f}" y="322" text-anchor="middle">{r["horizon"]}</text>')
    for key,color,label,lx in [("mean_model_rmse","#155eaa","Fitted linear model",145),("mean_persistence_rmse","#b45309","Persistence baseline",430)]:
        coords=[(x(i),y(r[key])) for i,r in enumerate(summaries)]
        points=" ".join(f"{a:.2f},{b:.2f}" for a,b in coords)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for a,b in coords:
            parts.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="5" fill="{color}"/>')
        parts.append(f'<path d="M{lx} 370h25" stroke="{color}" stroke-width="3"/><text x="{lx+33}" y="374">{label}</text>')
    parts.append('<text x="400" y="344" text-anchor="middle">Rollout horizon (steps)</text></g></svg>')
    return "\n".join(parts)+"\n"


def main():
    report=matrix()
    directory=Path("results")
    directory.mkdir(exist_ok=True)
    (directory/"matrix.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    with (directory/"matrix.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=["training_seed","seed","horizon","rollout_rmse","persistence_baseline_rmse"])
        writer.writeheader()
        writer.writerows(report["rows"])
    (directory/"rollout_rmse.svg").write_text(svg(report["summary"]))
    print(json.dumps(report["summary"],indent=2))


if __name__ == "__main__":
    main()
