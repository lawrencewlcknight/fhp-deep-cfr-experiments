"""Continuation state, horizon, lineage, and cloud isolation regressions."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import torch

from deep_cfr_poker.sd_cfr_disk import DiskSDCFRArchive, DiskArchiveReader, sha256
from deep_cfr_poker.sd_cfr_parallel import ParallelStructuredSingleDeepCFRSolver
from deep_cfr_poker.sd_cfr_training_state import save_training_state, load_training_state
from deep_cfr_poker.seeding import set_seed
from deep_cfr_poker.solver import DeepCFRSolver
from experiments.fhp.exp1_sd_cfr_efficiency.run import compare_trees
from experiments.fhp.exp8_sd_cfr_rich_ae_48h import train as original_train
from experiments.fhp.exp15_sd_cfr_rich_ae_72h import config, train, source
from gcp import exp15_sd_cfr_rich_ae_72h_batch as batch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


@pytest.mark.parametrize("capacity", [17, 4096])
def test_rich_continuation_matches_uninterrupted_optimizer_replay_rng_and_archive(tmp_path, capacity):
    learner = dict(num_iterations=2, num_traversals=8, advantage_network_layers=(8, 8),
                   memory_capacity=capacity, batch_size_advantage=2,
                   advantage_network_train_steps=2, evaluation_interval=2,
                   feature_encoder_id="fhp_hand_board_strategic_ae_v1")
    execution = dict(parallel_backend="serial", parallel_num_workers=8,
                     parallel_run_seed=0, parallel_chunk_rows=3)

    def signature(solver, result):
        return copy.deepcopy(dict(model=DeepCFRSolver.extract_full_model(solver, include_buffers=False),
            replay=[dict(rows=b.as_batch(), add_calls=b.add_calls) for b in solver.advantage_buffers],
            losses=result.advantage_losses, iteration=result.diagnostics["iteration"]))

    set_seed(0)
    original = tmp_path / "source"
    with ParallelStructuredSingleDeepCFRSolver(**learner, **execution) as solver:
        solver.archive = DiskSDCFRArchive(solver, original / "archive", chunk_iterations=2)
        solver.solve()
        checkpoint = solver.archive.checkpoint(original / "archive/time_48h.json")
        state = save_training_state(solver, original, checkpoint, config=learner, execution=execution,
            context=dict(seed=0, smoke=True, hours=[48], active_seconds=1.0,
                         records=[dict(path="archive/time_48h.json", sha256=sha256(checkpoint))]))
        result = solver.solve()
        expected = signature(solver, result)
        final = solver.archive.checkpoint(original / "archive/reference_72h.json")
        reader = DiskArchiveReader(final, solver._game)
        history = [reader.weights(p, i) for i in range(1, 5) for p in (0, 1)]
    before = {p: sha256(p) for p in original.rglob("*") if p.is_file()}
    set_seed(999)
    restored, _ = load_training_state(state, tmp_path / "continued/archive",
                                     expected_config=learner, expected_execution=execution)
    with restored:
        assert restored.feature_encoder.policy_size == 231
        assert restored._iteration == 3
        result = restored.solve()
        assert compare_trees(expected, signature(restored, result))["exact"]
        final = restored.archive.checkpoint(tmp_path / "continued/archive/time_72h.json")
        reader = DiskArchiveReader(final, restored._game)
        assert compare_trees(history, [reader.weights(p, i) for i in range(1, 5) for p in (0, 1)])["exact"]
    assert before == {p: sha256(p) for p in original.rglob("*") if p.is_file()}


def continuation_smoke(tmp_path, monkeypatch, *, ray=False):
    if not ray:
        execution = config.execution_config
        monkeypatch.setattr(original_train.config, "execution_config",
                            lambda seed: dict(execution(seed), parallel_backend="serial"))
        monkeypatch.setattr(config, "execution_config", original_train.config.execution_config)
    original_train.run_worker(tmp_path / "original", 0, smoke=True)
    original = tmp_path / "original/workers" / original_train.config.task_name(0)
    before = {p: sha256(p) for p in original.rglob("*") if p.is_file()}
    state = original / "training_state/manifest.json"
    old = json.loads(state.read_text())
    train._continue(tmp_path / "continued", 0, state, smoke=True)
    worker = tmp_path / "continued/workers" / config.task_name(0)
    manifest = json.loads((worker / "run_manifest.json").read_text())
    assert config.checkpoint_hours(manifest) == tuple(range(6, 73, 6))
    assert manifest["continuation"]["source_state_sha256"] == sha256(state)
    rows = json.loads((worker / "checkpoint_manifest.json").read_text())
    original_rows = json.loads((original / "checkpoint_manifest.json").read_text())
    assert rows[:8] == original_rows
    assert [r["checkpoint_target_hours"] for r in rows[8:]] == [54, 60, 66, 72]
    new = json.loads((worker / "training_state/manifest.json").read_text())
    assert new["next_iteration"] > old["next_iteration"]
    assert new["nodes_touched"] > old["nodes_touched"]
    assert new["active_seconds"] > old["active_seconds"]
    assert new["hours"] == list(config.TARGET_HOURS)
    assert before == {p: sha256(p) for p in original.rglob("*") if p.is_file()}
    return worker


def test_native_horizon_and_source_prefix_are_preserved(tmp_path, monkeypatch):
    continuation_smoke(tmp_path, monkeypatch)


@pytest.mark.skipif(os.environ.get("RUN_RAY_SD_CFR_TESTS") != "1", reason="cloud real-Ray gate")
def test_real_ray_rich_continuation(tmp_path, monkeypatch):
    from experiments.fhp.exp2_sd_cfr_24h.evaluate import checkpoint_index
    continuation_smoke(tmp_path, monkeypatch, ray=True)
    assert len(checkpoint_index(tmp_path / "continued", smoke=True, experiment=config)) == 12


def test_mandatory_historical_source_identity(tmp_path, monkeypatch):
    raw = b'{"seed": 0}'
    monkeypatch.setattr(source, "CONTRACT", dict(workers={"0": dict(files={
        "training_state/manifest.json": source.digest(raw)})}))
    assert source.validate_metadata({"training_state/manifest.json": raw}, 0) == {"seed": 0}
    with pytest.raises(ValueError, match="identity"):
        source.validate_metadata({"training_state/manifest.json": raw + b" "}, 0)
    with pytest.raises(ValueError, match="original seeds"):
        source.validate_metadata({}, 1)
    with pytest.raises(ValueError, match="full training_state"):
        train.run_worker(tmp_path / "out", 0, resume_state=tmp_path / "time_48h.json")
    result = subprocess.run([sys.executable, "-m", batch.MODULE + ".train",
        "--seed", "0", "--output-root", str(tmp_path)],
        text=True, capture_output=True)
    assert result.returncode == 2 and "--resume-state" in result.stderr


def test_reporting_rejects_wrong_source_or_horizon():
    manifest = dict(checkpoints_hours=list(config.TARGET_HOURS), seed=0, smoke=False,
        config=json.loads(json.dumps(config.solver_config())), experiment_metadata=config.EXPERIMENT_METADATA,
        continuation=dict(source_hours=list(config.HOURS), additional_hours=24,
            source_state_sha256=source.CONTRACT["workers"]["0"]["files"]["training_state/manifest.json"]))
    assert config.checkpoint_hours(manifest)[-1] == 72
    for change in ({"additional_hours": 48}, {"source_state_sha256": "wrong"}):
        damaged = copy.deepcopy(manifest)
        damaged["continuation"].update(change)
        with pytest.raises(ValueError):
            config.checkpoint_hours(damaged)


def test_batch_is_three_seeds_with_pinned_runtime_and_safe_separate_output():
    for kind, count in (("smoke", 1), ("train", 3)):
        job = batch.build_job(source_uri=batch.BUCKET + "/source/test.tar.gz", source_sha256="a" * 64,
                              output_uri=batch.BUCKET + "/sd15-test", kind=kind)
        group = job["taskGroups"][0]
        assert group["taskCount"] == group["parallelism"] == count
        assert group["taskSpec"]["computeResource"] == dict(cpuMilli=16000, memoryMib=14000)
        assert 0 < batch.TASK_MEMORY_MIB < batch.VM_MEMORY_MIB == 16384
        assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-highcpu-16"
        assert config.REFERENCE_VM["machine_type"] == "n2-highcpu-16"
        assert config.REFERENCE_VM["memory_gib"] == 16
        assert config.EXPERIMENT_METADATA["source_reference_vm"]["machine_type"] == "n2-standard-16"
        assert config.EXPERIMENT_METADATA["source_reference_vm"]["memory_gib"] == 64
        script = group["taskSpec"]["runnables"][0]["script"]["text"]
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        assert "uv python install 3.11.18" in script
        assert "--if-generation-match=0" in script
        assert "runtime_contract() == CONTRACT['runtime']" in script
        assert ("--resume-state" in script) == (kind == "train")
        assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    for uri in (source.SOURCE_URI, source.SOURCE_URI + "/continued", batch.BUCKET):
        with pytest.raises(ValueError):
            batch.validate_output(uri)


def test_preflight_rejects_wrong_bucket_and_truncated_source(monkeypatch):
    monkeypatch.setattr(batch, "cloud", lambda *args: b'{"location": "US"}')
    with pytest.raises(ValueError, match="europe-west1"):
        batch.preflight(batch.BUCKET + "/sd15-test")
    def fake_cloud(*args):
        if args[0] == "buckets":
            return b'{"location": "EUROPE-WEST1"}'
        return b'{"chunks": []}'
    monkeypatch.setattr(batch, "cloud", fake_cloud)
    monkeypatch.setattr(batch, "validate_metadata", lambda files, seed: dict(
        learner=dict(path="learner.pt", size_bytes=100), buffers=[]))
    monkeypatch.setattr(batch, "inventory", lambda uri: {"learner.pt": 99})
    with pytest.raises(ValueError, match="Missing/truncated state"):
        batch.preflight(batch.BUCKET + "/sd15-test")


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="source packaging runs in the development checkout")
def test_package_contains_original_learner_and_only_exp15_overlays(tmp_path):
    archive = tmp_path / "source.tar.gz"
    batch.prepare_source(ROOT, archive)
    with tarfile.open(archive) as bundle:
        name = "deep_cfr_poker/sd_cfr_parallel.py"
        expected = subprocess.check_output(["git", "show", f"{source.SOURCE_COMMIT}:{name}"], cwd=ROOT)
        assert bundle.extractfile(name).read() == expected
        record = json.load(bundle.extractfile("experiment15_source_manifest.json"))
        assert record["learner_commit"] == source.SOURCE_COMMIT
        assert record["machine_type"] == "n2-highcpu-16"
        assert record["task_memory_mib"] == 14000
        assert all(n.startswith((batch.DIRECTORY + "/", "gcp/exp15_", "tests/test_exp15_"))
                   for n in record["overlay_sha256"])
