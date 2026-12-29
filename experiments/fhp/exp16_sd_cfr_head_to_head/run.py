"""Evaluate the frozen SD-CFR policies. No learner or optimiser is started."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

import numpy as np

from experiments.fhp.retrospective_sd_cfr_internal_evaluation import run as league

from .inputs import CONTINUATION, HERE, checksum, verify_local
from .schedule import LABELS, PHASES, SCOPES, schedule, specification


def implementation():
    root = HERE.parents[2]
    files = [CONTINUATION, Path(league.__file__)]
    for folder in (root / "deep_cfr_poker", root / "fhp_evaluation", HERE):
        files.extend(folder.rglob("*.py"))
    files.append(root / "deep_cfr_poker/rich_ae/provenance.json")
    return dict(
        files={str(p.relative_to(root)): checksum(p) for p in sorted(files)},
        python=platform.python_version(), platform=sys.platform, architecture=platform.machine(),
        packages={name: version(name) for name in ("numpy", "torch", "open_spiel", "scipy", "matplotlib")},
    )


@lru_cache(maxsize=1)
def game():
    from deep_cfr_poker.game import load_fhp_game

    return load_fhp_game()


@lru_cache(maxsize=2)
def load_policy(path, expected, experiment):
    from deep_cfr_poker.sd_cfr_disk import DiskArchiveReader, DiskSampledPolicy
    from deep_cfr_poker.steinberger_fhp_storage import SteinbergerFHPSampledPolicy

    if checksum(path) != expected:
        raise ValueError(f"Checkpoint changed after verification: {path}")
    # The parent hashes each distinct payload once before spawning workers.
    if experiment == 15:
        return DiskSampledPolicy(DiskArchiveReader(path, game(), verify=False))
    if experiment == 11:
        return SteinbergerFHPSampledPolicy(path, game=game(), verify=False)
    raise ValueError("Unknown experiment")


def label(r):
    return f"{LABELS[r['experiment']]} / seed {r['seed']} / {r['nominal_hours']} h"


def replay_smoke(a, b, result):
    """Replay both seats independently and verify draws against the mixture rules."""
    from deep_cfr_poker.steinberger_fhp_storage import sample_linear_iteration
    from fhp_evaluation.duplicate import play_hand

    master = np.random.default_rng(result["seed"])
    chance, action = master.integers(0, 2**63 - 1, size=(2, 2), dtype=np.int64)
    seats = np.zeros((2, 2))
    for i in range(2):
        for swap, policies in enumerate(((a, b), (b, a))):
            payoffs = play_hand(game(), policies, chance_seed=chance[i], action_seed=action[i])
            if sum(payoffs) != 0:
                raise ValueError("Expected a zero-sum FHP hand")
            seats[swap, i] = payoffs[swap]
            for seat, policy in enumerate(policies):
                rng = np.random.default_rng(np.random.SeedSequence([int(action[i]), seat, 934781]))
                n = policy.reader.count
                expected = {
                    player: (int(rng.integers(1, n + 1)) if hasattr(policy.reader, "contract")
                             else sample_linear_iteration(rng, n))
                    for player in (0, 1)
                }
                if policy.selected_iterations != expected:
                    raise ValueError("Historical draw or seat assignment mismatch")
    if (list(seats.mean(axis=1)) != [result[f"policy_a_player{i}_mean_chips"] for i in (0, 1)]
            or not math.isclose(seats.mean(axis=0).std(ddof=1), result["std_chips_per_pair"])):
        raise ValueError("Duplicate smoke match did not replay")


def execute_task(root, task):
    from fhp_evaluation.duplicate import evaluate_duplicate_match

    start = time.perf_counter()
    a, b = task["policy_a"], task["policy_b"]
    left, right = [
        load_policy(root / r["manifest"], r["sha256"], r["experiment"]) for r in (a, b)
    ]
    if left is right or left.reader.count != a["iterations"] or right.reader.count != b["iterations"]:
        raise ValueError("Incompatible policy prefix or shared mutable policy")
    result = evaluate_duplicate_match(
        game(), left, right, num_deals=task["num_deals"], seed=task["evaluation_seed"],
        seed_layout="split", policy_a_name=label(a), policy_b_name=label(b),
    ).to_dict()
    if task["stage"] == "smoke":
        replay_smoke(left, right, result)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = dict(task=task, result=result, elapsed_seconds=time.perf_counter() - start,
               worker_peak_rss_mib=rss / (1024**2 if sys.platform == "darwin" else 1024))
    return dict(row, result_sha256=league.digest(row))


def validate_result(row, task):
    league.validate_result(row, task)
    r = row["result"]
    mean = r["mean_chips_per_hand"]
    se = r["se_chips_per_hand"]
    seats = (r["policy_a_player0_mean_chips"] + r["policy_a_player1_mean_chips"]) / 2
    if (r["seed"] != task["evaluation_seed"] or r["common_random_numbers"] is not True
            or r["policy_a"] != label(task["policy_a"]) or r["policy_b"] != label(task["policy_b"])
            or row["elapsed_seconds"] <= 0 or row["worker_peak_rss_mib"] <= 0
            or not math.isclose(mean, seats, abs_tol=1e-10)
            or se < 0 or not math.isclose(se, r["std_chips_per_pair"] / math.sqrt(task["num_deals"]))
            or not math.isclose(mean * 10, r["mean_mbb_per_hand"])
            or not math.isclose(se * 10, r["se_mbb_per_hand"])):
        raise ValueError("Inconsistent duplicate result")


def collect(tasks, folder, *, partial=False):
    """Only accept a unique, compatible shard for each scheduled task, in plan order."""
    files = {p.stem: p for p in folder.glob("*.json")}
    ids = {t["task_id"] for t in tasks}
    if len(ids) != len(tasks) or not files.keys() <= ids:
        raise ValueError("Duplicate task or unexpected match shard")
    rows = []
    for task in tasks:
        path = files.get(task["task_id"])
        if path:
            row = league.read_json(path)
            validate_result(row, task)
            rows.append(row)
        elif not partial:
            raise ValueError(f"Missing shard {task['task_id']}")
    return rows


def run_phase(root, tasks, folder, workers):
    from deep_cfr_poker.sd_cfr_disk import write_json

    folder.mkdir(parents=True, exist_ok=True)
    done = {row["task"]["task_id"] for row in collect(tasks, folder, partial=True)}
    pending = [t for t in tasks if t["task_id"] not in done]
    if pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=league.initialise_worker) as pool:
            # Limit the production working set to one pair of memory-mapped archives.
            batches = (groupby(pending, key=lambda t: t["cell_id"]) if tasks[0]["stage"] == "production"
                       else [("checks", pending)])
            for batch, group in batches:
                futures = {pool.submit(execute_task, root, t): t for t in group}
                for future in as_completed(futures):
                    task = futures[future]
                    row = future.result()
                    validate_result(row, task)
                    write_json(folder / (task["task_id"] + ".json"), row)
                    done.add(task["task_id"])
                print(f"{folder.name} {batch} {len(done)}/{len(tasks)} shards complete", flush=True)
    return collect(tasks, folder)


def pin_run(output, spec, phases):
    from deep_cfr_poker.sd_cfr_disk import write_json

    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        if league.read_json(path) != spec:
            raise ValueError("Scope, schedule, inputs or implementation changed. Use a fresh output.")
    else:
        if any(output.iterdir()):
            raise ValueError("Refusing to mix unrecognised results")
        write_json(path, spec)
    streams = [
        dict(stage=t["stage"], task_id=t["task_id"], seed=t["evaluation_seed"], pairs=t["num_deals"])
        for tasks in phases.values() for t in tasks
    ]
    stream_path = output / "streams.json"
    if stream_path.exists() and league.read_json(stream_path) != streams:
        raise ValueError("Saved random streams changed")
    write_json(stream_path, streams)
    for tasks in phases.values():
        for task in tasks:
            task["protocol_sha256"] = league.digest(spec)


def run(root, output, *, workers, scope, through):
    from deep_cfr_poker.sd_cfr_disk import write_json

    from .analysis import publish

    phases = schedule(scope)
    spec = specification(scope, phases, implementation())
    start = time.perf_counter()
    checked = verify_local(root)
    pin_run(output, spec, phases)
    write_json(output / "verified_inputs.json", dict(**checked, seconds=time.perf_counter() - start))
    for phase in PHASES:
        rows = run_phase(root, phases[phase], output / phase, workers)
        if phase == "pilot":
            cost = league.cost_estimate(rows, phases["production"], workers)
            cost["peak_worker_rss_mib"] = max(r["worker_peak_rss_mib"] for r in rows)
            cost["pilot_pairs_per_worker_second"] = (
                sum(r["task"]["num_deals"] for r in rows) / sum(r["elapsed_seconds"] for r in rows)
            )
            write_json(output / "pilot_estimate.json", cost)
            print(json.dumps({k: v for k, v in cost.items() if not k.startswith("per_cell")}), flush=True)
        if phase == "production":
            publish(rows, output, spec)
        if phase == through:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scope", choices=SCOPES, default="full")
    parser.add_argument("--through", choices=PHASES, default="pilot")
    parser.add_argument("--plan", action="store_true", help="Print budgets without loading policies")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(specification(args.scope, schedule(args.scope), {}), indent=2))
        return
    if not args.source_root or not args.output or args.workers < 1:
        parser.error("Supply --source-root, --output and a positive worker count")
    run(args.source_root, args.output, workers=args.workers, scope=args.scope, through=args.through)


if __name__ == "__main__":
    main()
