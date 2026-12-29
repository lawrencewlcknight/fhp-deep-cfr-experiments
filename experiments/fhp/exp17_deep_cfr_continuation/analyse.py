"""Summarise the paired five-seed continuation from analytical files only."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess

from . import config, worker

OPPONENTS = ("candid_statistician", "loose_aggressive", "loose_passive",
             "tight_aggressive", "tight_passive")


def score(row):
    # Same five opponents and equal weights as the FHP thesis comparison.
    return statistics.mean(row[f"vs_{name}_mbb_per_hand"] for name in OPPONENTS)


def summary(values):
    return dict(mean=statistics.mean(values),
                standard_error=statistics.stdev(values) / math.sqrt(len(values)))


def collect(root, run_id):
    for seed in config.SEEDS:
        folder = root / f"seed_{seed}"
        remote = f"{config.BUCKET}/{run_id}/seed_{seed}"
        (folder / "analysis").mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", f"{remote}/checkpoint_curves.csv",
                        str(folder)], check=True)
        # Includes the raw evaluation for each historical and new checkpoint.
        subprocess.run(["gcloud", "storage", "rsync", "--recursive", f"{remote}/analysis",
                        str(folder / "analysis")], check=True)


def analyse(root, run_id):
    scores = {}
    for seed in config.SEEDS:
        folder = root / f"seed_{seed}" / "analysis"
        plan = config.plan(seed, run_id)
        result = json.loads((folder / "continuation_summary.json").read_text())
        rows = json.loads((folder / "checkpoint_metrics.json").read_text())
        old = worker.check_parent(rows, plan)
        final = rows[-1]
        if (result["experiment_id"] != 17 or result["run_id"] != run_id or result["seed"] != seed
                or result["parent_run_id"] != plan["parent"]["run_id"]
                or final["iteration"] != result["final_iteration"]
                or final["active_training_seconds"] < plan["target_active_hours"] * 3600
                or "training_budget" not in final["reasons"]
                or any(row["seed"] != seed for row in rows)):
            raise ValueError(f"Missing or inconsistent continuation for seed {seed}")
        scores[seed] = dict(parent=score(old), final=score(final), change=score(final) - score(old),
                            active_hours=final["active_training_seconds"] / 3600,
                            total_hours=final["total_training_seconds"] / 3600,
                            nodes=final["nodes_touched"])
        for hour in (72, 96, 120):
            point = next((r for r in rows if r["total_training_seconds"] >= hour * 3600), None)
            if point is not None:
                scores[seed][f"at_{hour}h_total"] = score(point)
    # Never reduce the cohort to the faster seeds to publish a common-time comparison.
    fields = ("parent", "final", "change", "at_72h_total", "at_96h_total", "at_120h_total")
    returns = {k: summary([s[k] for s in scores.values()]) for k in fields
               if all(k in s for s in scores.values())}
    return dict(experiment_id=17, run_id=run_id, seeds=list(config.SEEDS),
                opponents=OPPONENTS, per_seed=scores, returns_mbb_per_hand=returns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--download", action="store_true", help="Fetch analytical files first")
    args = parser.parse_args()
    config.validate_run_id(args.run_id)
    root = Path("cloud_outputs") / args.run_id
    if args.download:
        collect(root, args.run_id)
    result = analyse(root, args.run_id)
    path = root / "aggregate_summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
