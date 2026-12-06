"""Experiment-level stopping, recovery, recording, and budget checks."""
import json
from copy import deepcopy

import pytest
import torch

from experiments.fhp.single_deep_cfr_steinberger_reference_72h import run
from experiments.fhp.single_deep_cfr_steinberger_reference_72h.config import (
    COMPARISON_SEEDS, RECORDING_CONFIG, TRAINING_CONFIG, build_config,
)


def test_author_work_and_smoke_topology_are_explicit():
    config = build_config()
    assert COMPARISON_SEEDS == (1234, 2025, 31415, 27182, 16180)
    assert config["logical_shards"] * config["num_traversals"] == 300_000
    assert config["logical_shards"] * config["memory_capacity"] == 40_000_000
    assert config["logical_shards"] * config["batch_size"] == 10_240
    assert config["advantage_train_steps"] == 4_000
    assert config["learning_rate"] == .001 and config["grad_clip_norm"] == 10
    smoke = build_config(smoke=True)
    for name in ("card_width", "network_width", "logical_shards"):
        assert smoke[name] == config[name]
    assert RECORDING_CONFIG["checkpoint_interval_seconds"] == 1800
    assert RECORDING_CONFIG["full_checkpoint_interval_seconds"] == 7200
    assert RECORDING_CONFIG["endpoint_rule_pairs"] == 10_000
    assert config == TRAINING_CONFIG


def test_smoke_iteration_limit_resume_and_complete_boundary(tmp_path):
    output = tmp_path / "run"
    first = run.run_training(output_dir=output, seed=1234, smoke=True,
                             training_hours=1, max_iterations=1)
    assert first["status"] == "iteration_limit_reached"
    assert first["iteration"] == 1
    assert (output / first["policy_manifest_path"]).is_file()
    assert (output / "checkpoints/latest.pt").is_file()
    saved = torch.load(output / "checkpoints/latest.pt", weights_only=False)
    assert saved["type"] == run.CHECKPOINT_TYPE
    assert saved["run"]["metrics"][-1]["iteration"] == 1
    assert saved["run"]["sessions"][0]["max_iterations"] == 1
    saved_wall = saved["run"]["completed_session_wall_seconds"]
    assert saved_wall > 0
    second = run.run_training(output_dir=output, seed=1234, smoke=True,
                              training_hours=1, max_iterations=2, resume=True)
    assert second["status"] == "iteration_limit_reached"
    assert second["iteration"] == 2 and second["resume_count"] == 1
    assert second["nodes_touched"] > first["nodes_touched"]
    resumed_state = torch.load(output / "checkpoints/latest.pt", weights_only=False)
    assert resumed_state["run"]["completed_session_wall_seconds"] > saved_wall
    assert second["persisted_cumulative_wall_seconds_through_checkpoint_start"] > saved_wall
    rows = json.loads((output / "analysis/checkpoint_metrics.json").read_text())
    assert [row["iteration"] for row in rows] == [1, 2]
    assert all(row["monitor_pairs_per_opponent"] == 2 for row in rows)
    assert all(row["historical_weighting"] == "linear" for row in rows)
    done = run.run_training(output_dir=tmp_path / "complete", seed=1234,
                            smoke=True, training_hours=1e-10)
    assert done["status"] == "complete" and done["iteration"] == 1
    assert done["active_training_seconds"] >= 1e-10 * 3600


def test_resume_rejects_changed_seed_config_and_sources(tmp_path, monkeypatch):
    output = tmp_path / "run"
    run.run_training(output_dir=output, seed=1234, smoke=True,
                     training_hours=1, max_iterations=1)
    with pytest.raises(ValueError, match="seed and learning"):
        run.run_training(output_dir=output, seed=2025, smoke=True,
                         training_hours=1, max_iterations=2, resume=True)
    with pytest.raises(ValueError, match="cannot decrease"):
        run.run_training(output_dir=output, seed=1234, smoke=True,
                         training_hours=.5, max_iterations=2, resume=True)
    original = run.software_metadata
    def changed():
        value = original()
        value["source_sha256"]["deep_cfr_poker/steinberger_fhp.py"] = "changed"
        return value
    monkeypatch.setattr(run, "software_metadata", changed)
    with pytest.raises(ValueError, match="source files"):
        run.run_training(output_dir=output, seed=1234, smoke=True,
                         training_hours=1, max_iterations=2, resume=True)


def test_endpoint_rules_are_distinct_from_checkpoint_monitor(tmp_path, monkeypatch):
    solver = run.SteinbergerFHPSolver(build_config(smoke=True), seed=1234,
                                     archive_dir=tmp_path / "archive")
    solver.train_iteration()
    calls = []
    def fake_evaluate(game, policy, **kwargs):
        calls.append(kwargs)
        names = ["candid_statistician"]
        if kwargs["include_diagnostic_agents"]:
            names += ["uniform_legal", "always_call"]
        return {"results": [{"policy_b": name, "mean_mbb_per_hand": 1.,
                              "ci95_low_mbb_per_hand": -1., "ci95_high_mbb_per_hand": 3.}
                             for name in names]}
    monkeypatch.setattr(run, "evaluate_checkpoint_policy", fake_evaluate)
    state = {"seed":1234, "training_config":build_config(smoke=True),
             "recording_config":deepcopy(RECORDING_CONFIG),
             "active_training_seconds":24 * 3600 + 2., "requested_training_hours":72.,
             "persistence_seconds":0., "evaluation_seconds":0., "metrics":[], "iterations":[]}
    row = run._record_policy(solver, state, tmp_path, reasons=["time"],
                             times=[24 * 3600], nodes=[])
    assert [call["num_deals"] for call in calls] == [1000, 10_000]
    assert [call["include_diagnostic_agents"] for call in calls] == [True, False]
    assert all(call["seed"] == 928371 for call in calls)
    assert row["is_24h_endpoint"] and row["endpoint_rule_pairs"] == 10_000
    assert (tmp_path / row["endpoint_evaluation_path"]).is_file()
    assert row["active_training_seconds"] > 24 * 3600


def test_invalid_and_conflicting_pilot_budgets_rejected(tmp_path):
    for options in ({"training_hours":0}, {"training_hours":float("nan")},
                    {"max_iterations":0}, {"max_iterations":1.5}, {"seed":-1},
                    {"full_recipe_pilot":True, "smoke":True},
                    {"full_recipe_pilot":True, "max_iterations":2}):
        with pytest.raises(ValueError):
            run.run_training(output_dir=tmp_path, **options)


def test_checkpoint_failure_preserves_previous_complete_file(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    run.atomic_torch_save(path, {"generation": 1})
    def interrupted(value, stream):
        stream.write(b"incomplete checkpoint")
        raise OSError("simulated interrupted write")
    with monkeypatch.context() as context:
        context.setattr(torch, "save", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            run.atomic_torch_save(path, {"generation": 2})
    assert torch.load(path, weights_only=False) == {"generation": 1}


def test_upload_publishes_archive_before_recovery_pointer(tmp_path, monkeypatch):
    import subprocess
    (tmp_path / "archive").mkdir()
    calls = []
    monkeypatch.setattr(run.subprocess, "run", lambda command, **kwargs: calls.append(command))
    run._sync(tmp_path, "gs://bucket/run")
    assert len(calls) == 2
    assert calls[0][-2:] == [str(tmp_path / "archive"), "gs://bucket/run/archive"]
    assert calls[1][-2:] == [str(tmp_path), "gs://bucket/run"]
    calls.clear()
    def failed(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(run.subprocess, "run", failed)
    with pytest.raises(subprocess.CalledProcessError):
        run._sync(tmp_path, "gs://bucket/run")
    assert len(calls) == 1  # Never advance latest.pt after a dependency failure.
