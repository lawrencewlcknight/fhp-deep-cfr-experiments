"""Checks for the five-seed FHP continuation. No cloud requests or production states."""
import base64
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace
import time

import pytest

from experiments.fhp.deep_cfr_paper_fhp_72h import run
from experiments.fhp.exp17_deep_cfr_continuation import analyse, config, worker
from gcp import exp17_deep_cfr_continuation_batch as batch

RUN = "fhp-exp17-paper-96h-test"


def task_script(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_batch_and_five_independent_parents():
    job = batch.build_job(RUN)
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-highmem-8"
    script = task_script(job)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "train --resume" in script and "--if-generation-match=0" in script
    assert "clever-overview" not in script
    assert config.original.SOURCE_ARCHIVE_SHA256 in script
    assert config.MANIFEST["environment_sha256"] in script
    assert 'SEEDS=(1234 2025 31415 27182 16180)' in script
    # Evaluate only the static array declarations from the generated job.
    declarations = script[script.index("SEEDS=("):script.index('TASK="')]
    for i, seed in enumerate(config.SEEDS):
        expected = config.plan(seed, RUN)
        assert expected["parent"]["run_id"].startswith("fhp-exp10-" if i == 0 else "fhp-exp12-")
        assert 96 < expected["target_active_hours"] < 96.5
        assert expected["target_active_hours"] * 3600 == pytest.approx(
            expected["parent"]["active_training_seconds"] + 86400)
        assert f"/seed_{seed}/checkpoints/latest.pt#" in expected["checkpoint_uri"]
        code = declarations + 'i=' + str(i) + '\necho "${SEEDS[$i]}" "${TARGETS[$i]}"\n' + (
            'echo "${STATES[$i]}"\necho "${PLANS[$i]}"')
        result = subprocess.check_output(["bash", "-c", code], text=True).splitlines()
        assert result[:2] == [f"{seed} {expected['target_active_hours']}", expected["checkpoint_uri"]]
        assert json.loads(result[2]) == expected


def test_recovery_uses_original_target_and_rejects_wrong_inputs():
    script = task_script(batch.build_job(RUN, resume=True, seeds=(31415, 1234)))
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "SEEDS=(31415 1234)" in script and "ACTION=recover" in script
    assert 'TARGETS=(' + ' '.join(str(config.plan(s, RUN)["target_active_hours"])
                                  for s in (31415, 1234)) + ')' in script
    for seeds in [(), (0,), (1234, 1234)]:
        with pytest.raises(ValueError):
            batch.build_job(RUN, resume=True, seeds=seeds)
    with pytest.raises(ValueError):
        batch.build_job(RUN, seeds=(1234,))
    with pytest.raises(ValueError):
        batch.build_job(config.original.ORIGINAL_RUN_ID)


def test_wrong_full_checkpoint_rejected_before_loading(tmp_path):
    path = tmp_path / "latest.pt"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        worker.check_file(path, {"size": 7, "md5_hash": "wrong"})


def test_all_seeds_resume_and_pair_with_their_own_history(monkeypatch, tmp_path):
    # Use real FHP traversals, fits, evaluation and checkpoint IO with tiny networks.
    # Advance only the test clock so production-length budgets take two iterations.
    tiny = run.build_config(smoke=True)
    monkeypatch.setattr(run, "build_config", lambda **kwargs: tiny)
    monkeypatch.setitem(run.RECORDING_CONFIG, "evaluation_pairs_per_opponent", 2)
    original_step = run.PaperFHPSolver.train_iteration
    clock = [0]
    monkeypatch.setattr(run, "time", SimpleNamespace(perf_counter=lambda: time.perf_counter()+clock[0]))

    def step(solver):
        result = original_step(solver)
        clock[0] += 3600 * (72 if solver.completed_iterations == 1 else 24) + 1
        return result

    monkeypatch.setattr(run.PaperFHPSolver, "train_iteration", step)
    for seed in config.SEEDS:
        original = tmp_path / f"parent_{seed}"
        folder = tmp_path / f"seed_{seed}"
        end = run.run_training(output_dir=original, seed=seed, training_hours=72)
        data = (original / "checkpoints/latest.pt").read_bytes()
        pin = config.MANIFEST["parents"][str(seed)]
        for field in ("iteration", "nodes_touched", "active_training_seconds",
                      "policy_fitting_seconds", "num_checkpoints"):
            monkeypatch.setitem(pin, field, end[field])
        monkeypatch.setitem(pin, "size", len(data))
        monkeypatch.setitem(pin, "md5_hash", base64.b64encode(
            hashlib.md5(data, usedforsecurity=False).digest()).decode())
        plan = config.plan(seed, RUN)
        for part in ("snapshots", "analysis/evaluations"):
            shutil.copytree(original / part, folder / part)
        (folder / "checkpoints").mkdir()
        (folder / "checkpoints/latest.pt").write_bytes(data)
        (folder / "experiment17.json").write_text(json.dumps(plan))
        worker.prepare(folder, plan, recovery=False)
        worker.prepare(folder, plan, recovery=True)
        with pytest.raises(ValueError, match="different continuation"):
            worker.prepare(folder, dict(plan, run_id="other"), recovery=True)
        result = run.run_training(output_dir=folder, seed=seed, resume=True,
                                  training_hours=plan["target_active_hours"])
        assert result["iteration"] == 2 and result["resume_count"] == 1
        assert (original / "checkpoints/latest.pt").read_bytes() == data
        assert result["active_training_seconds"] >= end["active_training_seconds"] + 86400
        worker.finish(folder, plan)
        with pytest.raises(ValueError, match="already completed"):
            worker.prepare(folder, plan, recovery=True)
    aggregate = analyse.analyse(tmp_path, RUN)
    assert len(aggregate["per_seed"]) == 5
    means = aggregate["returns_mbb_per_hand"]
    assert means["change"]["mean"] == pytest.approx(means["final"]["mean"] - means["parent"]["mean"])
    assert "at_120h_total" not in means
    (folder / "analysis/continuation_summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        analyse.analyse(tmp_path, RUN)
