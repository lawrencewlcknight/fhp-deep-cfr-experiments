"""Offline Experiment 16 coverage, including both real archive formats and the FHP game."""

import json
import subprocess
import sys
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import t

from experiments.fhp.exp16_sd_cfr_head_to_head import analysis, inputs, run, schedule
from experiments.fhp.retrospective_sd_cfr_internal_evaluation import run as league
from gcp import exp16_sd_cfr_head_to_head_batch as batch


@pytest.mark.parametrize("scope,cells,pairs", [
    ("primary", 15, 1_500_000), ("temporal", 39, 3_900_000), ("full", 84, 6_150_000),
])
def test_schedule(scope, cells, pairs):
    phases = schedule.schedule(scope)
    production = phases["production"]
    assert len(production) == pairs // 5_000
    assert len({r["task_id"] for r in production}) == len(production)
    assert len({r["cell_id"] for r in production}) == cells
    for name, n in [("smoke", 2), ("pilot", 128)]:
        assert len(phases[name]) == cells
        assert all(x["num_deals"] == n for x in phases[name])
    seeds = [t["evaluation_seed"] for tasks in phases.values() for t in tasks]
    assert len(set(seeds)) == len(seeds)
    assert production[:300] == schedule.schedule("primary")["production"]
    assert all(r["num_deals"] == 5000 for r in production)
    for r in production:
        a, b = r["policy_a"], r["policy_b"]
        if a["experiment"] == b["experiment"]:
            assert a["seed"] == b["seed"]
            assert (a["nominal_hours"], b["nominal_hours"]) in [(48, 24), (72, 48), (72, 60)]
        else:
            assert (a["experiment"], b["experiment"]) == (15, 11)
            assert a["nominal_hours"] == b["nominal_hours"]
    if scope == "full":
        assert len(production) == 1230
        assert len({r[k]["sha256"] for r in production for k in ("policy_a", "policy_b")}) == 32
        assert sum(r["contrast"].endswith("_72h_vs_60h") for r in production) == 8 * 20


@pytest.fixture
def tiny_archives(tmp_path, monkeypatch):
    from deep_cfr_poker.networks import build_network
    from deep_cfr_poker.rich_ae import make_encoder
    from deep_cfr_poker.sd_cfr_disk import DiskSDCFRArchive
    from deep_cfr_poker.steinberger_fhp_core import SteinbergerFHPValueNet
    from deep_cfr_poker.steinberger_fhp_features import SteinbergerFHPEncoder
    from deep_cfr_poker.steinberger_fhp_storage import LinearHistoryArchive

    network_type = "residual_layer_norm_centered_advantage_mlp"
    solver = SimpleNamespace(
        _game=run.game(), _num_players=2, _num_actions=3, _embedding_size=231,
        _advantage_network_type=network_type, _advantage_network_layers=[32] * 8,
        _advantage_networks=[build_network(network_type, 231, [32] * 8, 3) for _ in range(2)],
        archive=SimpleNamespace(metadata={"feature_encoder": make_encoder().metadata()}),
    )
    rich = DiskSDCFRArchive(solver, tmp_path / "rich/archive")
    encoder = SteinbergerFHPEncoder()
    network = SteinbergerFHPValueNet(encoder, card_width=192, width=64)
    reference = LinearHistoryArchive(tmp_path / "reference/archive", network, seed=1234,
                                     encoder_metadata=encoder.metadata(),
                                     config=dict(card_width=192, network_width=64))
    records = []
    for i, hour in enumerate((24, 48, 60, 72), 1):
        for player in (0, 1):
            rich.capture_from_solver(solver, player, i)
            reference.capture(network, player, i)
        for exp, seed, path in (
            (15, 0, rich.checkpoint(rich.root / f"time_{hour}h.json")),
            (11, 1234, reference.checkpoint(tmp_path / f"reference/policies/iter_{i}.json")),
        ):
            records.append(dict(experiment=exp, seed=seed, nominal_hours=hour, observed_hours=hour,
                                iterations=i, nodes=10 * i, sha256=inputs.checksum(path),
                                manifest=str(path.relative_to(tmp_path))))
    contract = tmp_path / "source.json"
    contract.write_text(json.dumps({"workers": {"0": {"files": {
        "archive/time_48h.json": records[2]["sha256"]
    }}}}))
    monkeypatch.setattr(inputs, "CONTINUATION", contract)
    monkeypatch.setattr(inputs, "CHECKPOINTS", records)
    return tmp_path, records


@pytest.mark.smoke
def test_native_replay_both_seats_temporal_and_resume(tiny_archives):
    root, records = tiny_archives
    assert inputs.verify_local(root)["chunks"] == 8
    tasks = []
    for i, (a, b) in enumerate([(6, 7), (6, 4), (7, 5)]):
        tasks.append(dict(stage="smoke", task_id=f"smoke_{i}", cell_id=f"cell_{i}",
                          policy_a=records[a], policy_b=records[b], evaluation_seed=91 + i,
                          num_deals=2))
    folder = root / "smoke"
    rows = run.run_phase(root, tasks, folder, 2)
    assert len(rows) == 3
    assert run.run_phase(root, tasks, folder, 1) == rows
    with pytest.raises(ValueError, match="incompatible"):
        run.collect([dict(t, evaluation_seed=9) for t in tasks], folder)
    with pytest.raises(ValueError, match="unexpected"):
        run.collect(tasks[1:], folder)
    with pytest.raises(ValueError, match="Duplicate"):
        run.collect(tasks + tasks[:1], folder)
    file = folder / "smoke_0.json"
    file.rename(folder / "saved")
    with pytest.raises(ValueError, match="Missing"):
        run.collect(tasks, folder)
    assert len(run.collect(tasks, folder, partial=True)) == 2
    file.write_text(json.dumps(dict(rows[0], elapsed_seconds=999)))
    with pytest.raises(ValueError, match="Corrupt"):
        run.collect(tasks, folder)
    with pytest.raises(ValueError, match="production"):
        analysis.matchups(rows)


def test_integrity_and_continuation(tiny_archives):
    root, records = tiny_archives
    files = inputs.inventory(root)
    payload = root / next(iter(files))
    buf = bytearray(payload.read_bytes())
    buf[-1] ^= 1
    payload.write_bytes(buf)
    with pytest.raises(ValueError, match="integrity"):
        inputs.verify_local(root)
    inputs.CONTINUATION.write_text(json.dumps({"workers": {"0": {"files": {"archive/time_48h.json": ""}}}}))
    with pytest.raises(ValueError, match="Experiment 8"):
        inputs.inventory(root)


@pytest.mark.parametrize("mutation", ["gap", "later", "weighting", "encoder", "path", "prefix"])
def test_reject_mismatched_manifest_even_with_updated_digest(tiny_archives, mutation):
    root, records = tiny_archives
    record = records[-1]
    path = root / record["manifest"]
    data = json.loads(path.read_text())
    if mutation == "gap":
        data["chunks"][0]["first_iteration"] += 1
    elif mutation == "later":
        data["chunks"][-1]["last_iteration"] += 1
    elif mutation == "weighting":
        data["weighting"] = "uniform"
    elif mutation == "encoder":
        data["encoder"]["feature_size"] = 231
    elif mutation == "prefix":
        data["chunks"][0]["sha256"] = "0" * 64
    else:
        data["chunks"][0]["path"] = "../bad.npy"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        inputs.inventory(root)
    record["sha256"] = inputs.checksum(path)
    with pytest.raises(ValueError):
        inputs.inventory(root)


def synthetic_rows(scope):
    # Simulated, well-separated cell means solely for exercising inference and rendering.
    for task in schedule.schedule(scope)["production"]:
        mean = (1 + task["policy_a"]["seed"] % 3) / 10
        yield dict(task=task, result_sha256="simulated", result=dict(
            num_deal_pairs=task["num_deals"], mean_chips_per_hand=mean, std_chips_per_pair=1,
            policy_a_player0_mean_chips=mean + 1, policy_a_player1_mean_chips=mean - 1,
        ))


def test_full_report(tmp_path):
    rows = list(synthetic_rows("full"))
    spec = schedule.specification("full", schedule.schedule("full"), {})
    analysis.publish(rows, tmp_path, spec)
    status = league.read_json(tmp_path / "SUCCESS.json")
    assert status["hands"] == 12_300_000
    assert len(status["analysis"]) == 8
    folder = tmp_path / "analysis"
    result = league.read_json(folder / "summary.json")
    assert len(result) == 10
    primary = result[0]
    assert primary["mean_mbb_per_hand"] == pytest.approx(2)
    assert primary["mc_se_mbb_per_hand"] == pytest.approx(
        10 * np.sqrt(20 * 4999 / 99999) / np.sqrt(1_500_000)
    )
    assert primary["decision"] == "Rich inputs"
    assert primary["seed_low"] == result[1]["seed_low"]
    temporal = next(s for s in result if s["contrast"] == "exp15_72h_vs_60h")
    assert temporal["seed_se_mbb_per_hand"] == pytest.approx(1 / np.sqrt(3))
    assert temporal["seed_low"] == pytest.approx(2 - t.ppf(.975, 2) / np.sqrt(3))
    assert len((folder / "leave_one_out.csv").read_text().splitlines()) == 33
    assert (folder / "analysis_summary.md").read_text().count("72 vs 60") == 2
    with pytest.raises(ValueError, match="Incomplete"):
        analysis.summarise(analysis.matchups(rows[:-1]), "full")


def test_selection_requires_both_intervals_and_all_omissions(monkeypatch):
    cells = analysis.matchups(synthetic_rows("primary"))
    for cell in cells:
        cell["mean_mbb_per_hand"] = -2
    assert analysis.summarise(cells, "primary")[0][0]["decision"] == "Steinberger-aligned"
    noisy = [dict(c, mc_se_mbb_per_hand=100) for c in cells]
    assert analysis.summarise(noisy, "primary")[0][0]["decision"] == "Inconclusive"
    for interval, omission in [((-3, 0), -2), ((-3, -1), 0), ((-3, -1), 1)]:
        monkeypatch.setattr(analysis, "cross_statistics", lambda m: (interval, {"omitted": omission}))
        assert analysis.summarise(cells, "primary")[0][0]["decision"] == "Inconclusive"
    with pytest.raises(ValueError, match="duplicate"):
        analysis.summarise(cells[:-1] + [cells[0]], "primary")


def test_pin_run(tmp_path):
    phases = schedule.schedule("primary")
    spec = schedule.specification("primary", phases, {"source": "test"})
    original = deepcopy(phases)
    run.pin_run(tmp_path, spec, phases)
    run.pin_run(tmp_path, spec, original)
    assert phases == original
    with pytest.raises(ValueError, match="changed"):
        run.pin_run(tmp_path, dict(spec, scope="full"), phases)


def test_bucket_policy(monkeypatch):
    for location, kind in [("US-CENTRAL1", "region"), ("EUROPE-WEST1", "dual-region")]:
        monkeypatch.setattr(inputs, "storage", lambda *args: json.dumps(
            {"location": location, "location_type": kind}))
        with pytest.raises(ValueError, match="regional"):
            inputs.check_bucket()


def test_selective_staging_and_preflight(tiny_archives, monkeypatch):
    root, records = tiny_archives
    files = inputs.inventory(root)
    copied = []

    def local_storage(*args):
        if args[0] == "buckets":
            return json.dumps(dict(location="EUROPE-WEST1", location_type="region"))
        if args[0] == "ls":
            return "\n".join(f"{chunk['size_bytes']} date {inputs.BUCKET}/{p}"
                             for p, chunk in files.items())
        assert args[:2] == ("cp", "--quiet")
        for uri in args[2:-1]:
            relative = Path(uri.removeprefix(inputs.BUCKET + "/"))
            copied.append(relative)
            (Path(args[-1]) / relative.name).write_bytes((root / relative).read_bytes())

    monkeypatch.setattr(inputs, "storage", local_storage)
    assert inputs.stage(root / "preflight", download=False)["chunks"] == len(files)
    assert sorted(copied) == sorted(Path(r["manifest"]) for r in records)
    copied.clear()
    inputs.stage(root / "staged", download=True)
    assert len(copied) == len(set(copied)) == len(records) + len(files)
    assert inputs.verify_local(root / "staged") == inputs.describe(files)


def test_pilot_stops_before_scoring_and_preserves_streams(tmp_path, monkeypatch):
    phases = []

    def trace(root, tasks, folder, workers):
        phases.append(folder.name)
        return [dict(task=t, elapsed_seconds=1, worker_peak_rss_mib=250) for t in tasks]

    monkeypatch.setattr(run, "verify_local", lambda root: {"manifests": 32})
    monkeypatch.setattr(run, "run_phase", trace)
    out = tmp_path / "out"
    run.run(tmp_path, out, workers=10, scope="full", through="pilot")
    assert phases == ["smoke", "pilot"]
    assert not (out / "SUCCESS.json").exists()
    assert not (out / "analysis").exists()
    cost = league.read_json(out / "pilot_estimate.json")
    assert cost["remaining_duplicate_pairs"] == 6_150_000
    assert cost["pilot_pairs_per_worker_second"] == 128
    (out / "streams.json").write_text("[]")
    with pytest.raises(ValueError, match="random streams"):
        run.run(tmp_path, out, workers=1, scope="full", through="pilot")


def test_batch_source_and_script(tmp_path):
    tar = tmp_path / "source.tar.gz"
    sha = batch.prepare_source(tar)
    assert sha == batch.prepare_source(tmp_path / "again.tar.gz")
    with tarfile.open(tar) as archive:
        assert all(p.endswith((".py", ".json")) for p in archive.getnames())
        archive.extractall(tmp_path, filter="data")
    subprocess.run([sys.executable, "-c",
                    f"from {batch.MODULE}.run import implementation; implementation()"],
                   cwd=tmp_path, check=True)
    job = batch.build_job("fhp-exp16-test", sha, scope="full", through="production",
                          workers=10, resume_from="fhp-exp16-stopped")
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n2-highcpu-16"
    spec = job["taskGroups"][0]["taskSpec"]
    assert spec["computeResource"]["memoryMib"] < 16384
    script = spec["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "fhp-exp16-stopped/results/production" in script
    assert script.index("check_bucket()") < script.index("--if-generation-match=0")
    assert "--through production" in script and "SUCCESS.json" in script
    with pytest.raises(ValueError):
        batch.build_job("fhp-exp15-old", sha, scope="full", through="pilot", workers=10)
