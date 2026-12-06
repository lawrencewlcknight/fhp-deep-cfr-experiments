"""Cloud job contracts; tests do not contact Google Cloud or start training."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile

import pytest

from gcp.deep_cfr_paper_fhp_72h_batch import build_job, make_parser, parse_seeds


def arguments(*extra, archive=False):
    source = (["--source-archive-uri", "gs://example/source.tar.gz",
               "--source-archive-sha256", "b" * 64] if archive else
              ["--repo-ref", "a" * 40])
    return make_parser().parse_args([
        "--output", "job.json", "--run-id", "exp10-test", *source, *extra,
    ])


def script_for(*extra, archive=False):
    return build_job(arguments(*extra, archive=archive))["taskGroups"][0]["taskSpec"][
        "runnables"][0]["script"]["text"]


def test_default_is_one_high_memory_cpu_vm_and_has_no_retry():
    job = build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 8000, "memoryMib": 60000}
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "604800s"
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-highmem-8"
    assert policy["provisioningModel"] == "STANDARD"
    assert policy["bootDisk"]["sizeGb"] == 200
    assert job["allocationPolicy"]["serviceAccount"]["email"] == (
        "fhp-deep-cfr-runner@clever-overview-399515.iam.gserviceaccount.com")
    assert "--training-hours 72.0" in script_for()


def test_full_commit_required_and_invalid_budgets_rejected():
    for flags in (
        ("--repo-ref", "main"), ("--repo-ref", "a" * 7),
        ("--training-hours", "nan"), ("--training-hours", "0"),
        ("--max-wall-hours", "72"), ("--max-wall-hours", "inf"),
        ("--max-wall-hours", "337"), ("--parallelism", "0"),
        ("--max-iterations", "0"), ("--bucket-root", "https://example.com"),
        ("--run-id", "../other"), ("--kind", "smoke", "--resume"),
        ("--source-archive-sha256", "b" * 64),
    ):
        with pytest.raises(ValueError):
            build_job(arguments(*flags))


@pytest.mark.parametrize("value", ["", "1234,1234", "1,word", "-1", "4294967296"])
def test_invalid_seed_lists_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_seeds(value)


def test_multiple_seeds_are_independent_tasks_with_bounded_parallelism():
    job = build_job(arguments("--seeds", "1234,2025,31415", "--parallelism", "2"))
    group = job["taskGroups"][0]
    assert group["taskCount"] == 3
    assert group["parallelism"] == 2
    assert "SEEDS=(1234 2025 31415)" in group["taskSpec"]["runnables"][0]["script"]["text"]


def test_resume_uses_saved_dependency_lock_and_freezes_before_training():
    script = script_for("--resume")
    assert 'test -s "$OUTPUT_DIR/environment_requirements.txt"' in script
    assert '-r "$OUTPUT_DIR/environment_requirements.txt"' in script
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in script
    assert script.index('gcloud storage rsync --recursive "$REMOTE_TASK"') < script.index("pip install")
    assert "Resume source identity changed:" in script
    assert '--no-deps -e "$REPOSITORY"' in script
    assert script.index("pip freeze --exclude-editable") < script.index("python -m experiments.")
    assert script.count("pip freeze") == 1
    assert script.index("trap publish_on_exit EXIT") < script.index("pip install")


@pytest.mark.parametrize("extra", [(), ("--resume", "--training-hours", "96"),
                                  ("--kind", "smoke"), ("--max-iterations", "1")])
@pytest.mark.parametrize("archive", [False, True])
def test_generated_bash_is_valid_and_carries_runner_contract(extra, archive):
    job = build_job(arguments(*extra, archive=archive))
    spec = job["taskGroups"][0]["taskSpec"]
    script = spec["runnables"][0]["script"]["text"]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert '--sync-uri "$REMOTE_TASK"' in script
    assert "--torch-num-threads 8" in script
    assert 'test -f "$OUTPUT_DIR/checkpoints/latest.pt"' in script
    assert "--if-generation-match=0" in script
    assert 'exit "$training_exit"' in script
    assert 'exit "$upload_exit"' in script
    assert "|| true" not in script
    assert "gcloud batch jobs submit" not in script
    assert 'venv --copies "$VENV_ROOT"' in script
    if archive:
        assert "git clone" not in script
        assert "b" * 64 in script
        assert "Source archive SHA256 does not match" in script
    else:
        assert 'checkout --detach ' + "a" * 40 in script
    if "--resume" in extra:
        assert "--training-hours 96.0" in script
        assert '--sync-uri "$REMOTE_TASK" --resume' in script
    if "--kind" in extra:
        assert '--sync-uri "$REMOTE_TASK" --smoke' in script
        assert "--training-hours 1e-05" in script
        assert "--training-hours 72.0" not in script
        assert spec["maxRunDuration"] == "7200s"
    if "--max-iterations" in extra:
        assert '--sync-uri "$REMOTE_TASK" --max-iterations 1' in script


@pytest.mark.parametrize("training_status,upload_status,expected", [(0, 0, 0), (0, 9, 9),
                                                                  (7, 0, 7), (7, 9, 7)])
def test_exit_trap_preserves_training_and_upload_failures(tmp_path, training_status,
                                                         upload_status, expected):
    script = script_for()
    trap_body = script[script.index("publish_on_exit() {"):]
    trap_body = trap_body[:trap_body.index("\npython -m pip")]
    harness = ("set -Eeuo pipefail\nOUTPUT_DIR=$1\nREMOTE_TASK=unused\n"
               f"gcloud() {{ return {upload_status}; }}\n"
               + trap_body + f"\nexit {training_status}\n")
    result = subprocess.run(["bash", "-c", harness, "trap-test", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == expected, result.stderr


def test_archive_digest_is_required_and_must_be_complete():
    for flags in (("--source-archive-sha256", ""),
                  ("--source-archive-sha256", "a" * 63),
                  ("--source-archive-uri", "gs://bucket"),
                  ("--source-archive-uri", "https://example/source.tar.gz")):
        with pytest.raises(ValueError):
            build_job(arguments(*flags, archive=True))


def archive_extraction_code():
    return script_for(archive=True).split("<<'SOURCE_PY'\n", 1)[1].split("\nSOURCE_PY", 1)[0]


def make_archive(path, extra=None):
    with tarfile.open(path, "w:gz") as bundle:
        for name in ("requirements.txt", "pyproject.toml"):
            data = b"source\n"
            member = tarfile.TarInfo(name)
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
        if extra is not None:
            bundle.addfile(extra, io.BytesIO(b"x") if extra.isfile() else None)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_archive_is_verified_before_extraction_and_valid_source_extracts(tmp_path):
    archive = tmp_path / "source.tar.gz"
    expected = make_archive(archive)
    destination = tmp_path / "repo"
    args = [sys.executable, "-c", archive_extraction_code(), str(archive), str(destination)]
    invalid = subprocess.run([*args, "0" * 64], capture_output=True, text=True)
    assert invalid.returncode != 0
    assert not destination.exists()
    subprocess.run([*args, expected], check=True)
    assert (destination / "requirements.txt").read_text() == "source\n"


@pytest.mark.parametrize("kind", ["traversal", "absolute", "symlink", "hardlink"])
def test_unsafe_archive_members_are_rejected(tmp_path, kind):
    member = tarfile.TarInfo("bad")
    if kind == "traversal":
        member.name = "../escape"
        member.size = 1
    elif kind == "absolute":
        member.name = str(tmp_path / "escape")
        member.size = 1
    else:
        member.type = tarfile.SYMTYPE if kind == "symlink" else tarfile.LNKTYPE
        member.linkname = "../escape"
    archive = tmp_path / "source.tar.gz"
    expected = make_archive(archive, member)
    destination = tmp_path / "repo"
    result = subprocess.run([sys.executable, "-c", archive_extraction_code(), str(archive),
                             str(destination), expected], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Unsafe source archive member" in result.stderr
    assert not (tmp_path / "escape").exists()
    assert not (destination / "requirements.txt").exists()


def test_resume_identity_check_refuses_changed_source(tmp_path):
    script = script_for("--resume", archive=True)
    code = script.split("<<'RESUME_PY'\n", 1)[1].split("\nRESUME_PY", 1)[0]
    saved = {"experiment": 10, "seed": 1234, "source_mode": "archive",
             "git_commit": None, "source_archive_sha256": "a" * 64}
    first, second = tmp_path / "saved.json", tmp_path / "current.json"
    first.write_text(json.dumps(saved))
    second.write_text(json.dumps({**saved, "source_archive_sha256": "b" * 64}))
    result = subprocess.run([sys.executable, "-c", code, str(first), str(second)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "Resume source identity changed: source_archive_sha256" in result.stderr


def cloud_source_metadata(args):
    script = build_job(args)["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]
    command = next(line for line in script.splitlines() if line.startswith('python - "$SOURCE_SEED"'))
    return json.loads(shlex.split(command)[3])


def test_default_and_legacy_arguments_omit_optional_source_metadata():
    args = arguments()
    assert args.reference_environment_uri is None
    assert "reference_environment_uri" not in cloud_source_metadata(args)
    assert "cohort" not in cloud_source_metadata(args)
    assert "reference_environment_requirements.txt" not in script_for()
    del args.reference_environment_uri
    assert build_job(args) == build_job(arguments())


@pytest.mark.parametrize("uri", ["", "gs://bucket", "gs://bucket/", "https://example/lock.txt",
                               "gs://bucket/lock file.txt"])
def test_reference_environment_requires_a_gcs_object_uri(uri):
    with pytest.raises(ValueError, match="reference-environment-uri"):
        build_job(arguments("--reference-environment-uri", uri))


def test_reference_environment_and_cohort_are_recorded_without_overriding_source():
    uri = "gs://example/original/seed_1234/environment_requirements.txt"
    args = arguments("--reference-environment-uri", uri, archive=True)
    args.cohort_metadata = {"experiment_id": 12, "original_experiment_id": 10,
                            "seeds": [2025, 31415, 27182, 16180]}
    source = cloud_source_metadata(args)
    assert source["experiment"] == 10
    assert source["source_archive_sha256"] == "b" * 64
    assert source["reference_environment_uri"] == uri
    assert source["cohort"] == args.cohort_metadata
    args.cohort_metadata = "invalid"
    with pytest.raises(ValueError, match="dictionary"):
        build_job(args)


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("reference", [False, True])
def test_dependency_install_uses_correct_lock_and_records_reference(tmp_path, resume, reference):
    uri = "gs://example/original/seed_1234/environment_requirements.txt"
    flags = ["--resume"] if resume else []
    if reference:
        flags += ["--reference-environment-uri", uri]
    script = script_for(*flags)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    install = script.split("python -m pip install --upgrade", 1)[1]
    install = "python -m pip install --upgrade" + install.split(
        'python -m pip install --no-cache-dir --no-build-isolation --no-deps -e', 1)[0]
    output = tmp_path / "output"
    output.mkdir()
    own_lock = output / "environment_requirements.txt"
    own_lock.write_text("own_saved_package==1\n")
    original_lock = tmp_path / "original.txt"
    original_lock.write_text("torch==2.7.0+cpu\nnumpy==1.26.4\n")
    pip_log, cloud_log = tmp_path / "pip.log", tmp_path / "cloud.log"
    harness = """set -Eeuo pipefail
OUTPUT_DIR=$1
REPOSITORY=$2
REFERENCE_LOCK=$3
PYTHON_BIN=$4
PIP_LOG=$5
CLOUD_LOG=$6
python() {
  if [[ "$1" = -m && "$2" = pip ]]; then
    printf '%s\\n' "$*" >> "$PIP_LOG"
  else
    "$PYTHON_BIN" "$@"
  fi
}
gcloud() {
  printf '%s\\n' "$*" >> "$CLOUD_LOG"
  cp "$REFERENCE_LOCK" "$4"
}
""" + install
    subprocess.run(["bash", "-c", harness, "install-test", str(output), str(tmp_path / "repo"),
                    str(original_lock), sys.executable, str(pip_log), str(cloud_log)], check=True)
    installs = pip_log.read_text()
    if resume:
        assert f'-r {own_lock}' in installs
        assert "reference_environment_requirements.txt" not in installs
        assert "--extra-index-url https://download.pytorch.org/whl/cpu" in installs
    elif reference:
        copied = output / "reference_environment_requirements.txt"
        assert copied.read_bytes() == original_lock.read_bytes()
        assert f'-r {copied}' in installs
        assert "--extra-index-url https://download.pytorch.org/whl/cpu" in installs
        assert json.loads((output / "reference_environment.json").read_text()) == {
            "uri": uri, "sha256": hashlib.sha256(original_lock.read_bytes()).hexdigest()}
    else:
        assert f'-r {tmp_path / "repo/requirements.txt"}' in installs
    assert cloud_log.exists() == (reference and not resume)
    assert (output / "reference_environment.json").exists() == (reference and not resume)
    assert own_lock.read_text() == "own_saved_package==1\n"


@pytest.mark.parametrize("key", ["reference_environment_uri", "cohort"])
def test_resume_rejects_changed_optional_identity_and_accepts_legacy_missing_keys(tmp_path, key):
    script = script_for("--resume", archive=True)
    code = script.split("<<'RESUME_PY'\n", 1)[1].split("\nRESUME_PY", 1)[0]
    original = {"experiment": 10, "seed": 1234, "source_mode": "archive",
                "git_commit": None, "source_archive_sha256": "b" * 64}
    saved, current = tmp_path / "saved.json", tmp_path / "current.json"
    saved.write_text(json.dumps(original))
    current.write_text(json.dumps({**original, "reference_environment_uri": None, "cohort": None}))
    subprocess.run([sys.executable, "-c", code, str(saved), str(current)], check=True)
    value = "gs://example/original/lock.txt" if key == "reference_environment_uri" else {"experiment_id": 12}
    current.write_text(json.dumps({**original, key: value}))
    result = subprocess.run([sys.executable, "-c", code, str(saved), str(current)],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert f"Resume source identity changed: {key}" in result.stderr
