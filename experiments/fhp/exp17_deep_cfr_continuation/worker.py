"""Checks that surround the archived Experiment 10 trainer on each Batch VM."""
import base64
import hashlib
import json
from pathlib import Path
import sys


def check_file(path, pin):
    """Compare the pinned GCS object's byte count and transport checksum before loading."""
    if path.stat().st_size != pin["size"]:
        raise ValueError("Checkpoint size differs from the parent's")
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if base64.b64encode(digest.digest()).decode() != pin["md5_hash"]:
        raise ValueError("Checkpoint checksum differs from the parent's")


def check_parent(rows, plan):
    pin = plan["parent"]
    if len(rows) < pin["num_checkpoints"]:
        raise ValueError("Missing inherited history")
    previous = rows[pin["num_checkpoints"] - 1]
    if (previous["seed"] != plan["seed"] or "training_budget" not in previous["reasons"]
            or any(previous[k] != pin[k] for k in ("iteration", "nodes_touched", "active_training_seconds"))
            or previous["cumulative_policy_fitting_seconds"] != pin["policy_fitting_seconds"]):
        raise ValueError("The recovered history does not match the original endpoint")
    return previous


def check_evidence(root, rows, seed):
    for row in rows:
        if row["seed"] != seed:
            raise ValueError("Mixed seeds in policy history")
        for key in ("policy_snapshot", "evaluation"):
            path = root / row[key + "_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row[key + "_sha256"]:
                raise ValueError(f"Changed {key} at iteration {row['iteration']}")


def prepare(root, plan, recovery):
    import torch

    checkpoint = root / "checkpoints/latest.pt"
    if recovery:
        saved = json.loads((root / "experiment17.json").read_text())
        if saved != plan:
            raise ValueError("Recovery belongs to a different continuation")
        if (root / "analysis/continuation_summary.json").exists():
            raise ValueError("This seed has already completed")
    else:
        check_file(checkpoint, plan["parent"])

    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    run, solver = state["run"], state["solver"]
    previous = check_parent(run["metrics"], plan)
    if (run["smoke"] or run["seed"] != plan["seed"] or solver["seed"] != plan["seed"]
            or run["active_training_seconds"] < previous["active_training_seconds"]
            or solver["completed_iterations"] < previous["iteration"]
            or solver["nodes_touched"] < previous["nodes_touched"]):
        raise ValueError("Invalid continuation state")
    if not recovery and (run["requested_training_hours"] != 72 or run["resume_count"] != 0
                         or run["active_training_seconds"] != previous["active_training_seconds"]
                         or solver["completed_iterations"] != previous["iteration"]
                         or solver["nodes_touched"] != previous["nodes_touched"]):
        raise ValueError("Expected the complete original 72-hour learner")
    if recovery and run["requested_training_hours"] not in (72, plan["target_active_hours"]):
        raise ValueError("Unexpected training target in recovery checkpoint")
    # The archived trainer also checks the game, source, software, seed and configuration.
    check_evidence(root, run["metrics"], plan["seed"])


def finish(root, plan):
    analysis = root / "analysis"
    end = json.loads((analysis / "training_summary.json").read_text())
    rows = json.loads((analysis / "checkpoint_metrics.json").read_text())
    old = check_parent(rows, plan)
    final = rows[-1]
    if (end["status"] != "complete" or end["smoke"] or end["resume_count"] < 1
            or end["requested_training_hours"] != plan["target_active_hours"]
            or end["num_checkpoints"] != len(rows) or "training_budget" not in final["reasons"]
            or any(end[k] != final[k] for k in ("seed", "iteration", "nodes_touched",
                                                "active_training_seconds", "total_training_seconds"))
            or any(b["iteration"] <= a["iteration"] or b["nodes_touched"] <= a["nodes_touched"]
                   for a, b in zip(rows, rows[1:]))):
        raise ValueError("Incomplete or inconsistent continuation")
    extra = (final["active_training_seconds"] - old["active_training_seconds"]) / 3600
    if extra + 1e-10 < plan["additional_active_hours"] or final["iteration"] <= old["iteration"]:
        raise ValueError("Continuation did not deliver its full active-time budget")
    check_evidence(root, rows, plan["seed"])
    result = dict(experiment_id=17, run_id=plan["run_id"], seed=plan["seed"],
                  parent_run_id=plan["parent"]["run_id"], additional_active_hours=extra,
                  additional_total_training_hours=(final["total_training_seconds"]
                                                   - old["total_training_seconds"]) / 3600,
                  target_active_hours=plan["target_active_hours"],
                  original_iteration=old["iteration"], final_iteration=final["iteration"],
                  new_nodes=final["nodes_touched"] - old["nodes_touched"],
                  final_policy=final["policy_snapshot_path"],
                  latest_checkpoint=end["latest_checkpoint_path"])
    (analysis / "continuation_summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    action, folder, spec = sys.argv[1:]
    root = Path(folder)
    plan = json.loads(Path(spec).read_text())
    if action == "finish":
        finish(root, plan)
    elif action in ("start", "recover"):
        prepare(root, plan, recovery=action == "recover")
    else:
        raise SystemExit("Unknown continuation action")
