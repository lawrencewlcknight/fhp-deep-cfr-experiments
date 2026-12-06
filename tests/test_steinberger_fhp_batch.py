"""Cloud specifications remain pinned, resumable, and explicit about work."""
import argparse

import pytest

from gcp.single_deep_cfr_steinberger_fhp_72h_batch import build_job, make_parser, parse_seeds


def arguments(*extra):
    return make_parser().parse_args([
        "--output", "/tmp/exp11-test.json", "--run-id", "exp11-test",
        "--repo-ref", "a" * 40, *extra,
    ])


def script(job):
    return job["taskGroups"][0]["taskSpec"]["runnables"][0]["script"]["text"]


def test_production_is_five_independent_72h_tasks():
    job = build_job(arguments())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["maxRunDuration"] == "604800s"
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 8000, "memoryMib": 60000}
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-highmem-8"
    assert policy["provisioningModel"] == "STANDARD"
    assert policy["bootDisk"] == {"sizeGb": 200, "type": "pd-balanced"}
    text = script(job)
    assert "SEEDS=(1234 2025 31415 27182 16180)" in text
    assert "--training-hours 72.0" in text
    assert "--full-recipe-pilot" not in text and "--max-iterations" not in text
    assert "--smoke" not in text
    assert "single_deep_cfr_steinberger_reference_72h.run train" in text


def test_full_recipe_pilot_preserves_production_configuration():
    for flag in (("--kind", "pilot"), ("--full-recipe-pilot",)):
        job = build_job(arguments(*flag))
        assert job["taskGroups"][0]["taskCount"] == 1
        assert job["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "86400s"
        assert "--full-recipe-pilot" in script(job)
        assert "--smoke" not in script(job)
        assert "--training-hours 72.0" in script(job)


def test_smoke_is_explicit_and_tiny():
    job = build_job(arguments("--kind", "smoke"))
    assert job["taskGroups"][0]["taskCount"] == 1
    assert "--smoke" in script(job)
    assert "--training-hours 1e-05" in script(job)
    assert job["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "7200s"


def test_resume_restores_source_and_dependencies_before_training():
    text = script(build_job(arguments("--resume")))
    assert 'test -f "$OUTPUT_DIR/checkpoints/latest.pt"' in text
    assert 'gcloud storage rsync --recursive "$REMOTE_TASK" "$OUTPUT_DIR"' in text
    assert '"git_commit", "source_archive_sha256"' in text
    assert '"$OUTPUT_DIR/environment_requirements.txt"' in text
    assert text.index("trap publish_on_exit EXIT") < text.index("pip install")
    assert text.index("pip freeze --exclude-editable") < text.index(".run train")
    assert "--resume" in text
    assert "--if-generation-match=0" in text
    trap = text[text.index("publish_on_exit()"):]
    assert trap.index('"$OUTPUT_DIR/archive" "$REMOTE_TASK/archive"') < trap.index('"$OUTPUT_DIR" "$REMOTE_TASK"')
    assert 'if (( upload_exit == 0 )) && [[ -d "$OUTPUT_DIR" ]]' in trap


def test_invalid_sources_limits_and_modes_are_rejected():
    for flags in (("--repo-ref", "main"), ("--training-hours", "nan"),
                  ("--training-hours", "0"), ("--max-wall-hours", "72"),
                  ("--max-wall-hours", "337"), ("--parallelism", "0"),
                  ("--kind", "smoke", "--resume"), ("--kind", "pilot", "--resume"),
                  ("--kind", "pilot", "--max-iterations", "2"),
                  ("--max-iterations", "0"), ("--run-id", "../escape"),
                  ("--source-archive-sha256", "b" * 64)):
        with pytest.raises(ValueError):
            build_job(arguments(*flags))


def test_source_archive_requires_digest_and_safe_extraction():
    args = make_parser().parse_args([
        "--output", "/tmp/exp11-test.json", "--run-id", "exp11-test",
        "--source-archive-uri", "gs://source/source.tar.gz",
        "--source-archive-sha256", "b" * 64,
    ])
    text = script(build_job(args))
    assert "Source archive SHA256 does not match" in text
    assert "Unsafe source archive member" in text
    assert "is_relative_to(root)" in text
    args.source_archive_sha256 = "short"
    with pytest.raises(ValueError):
        build_job(args)


def test_seed_selection_and_parallelism_are_explicit():
    job = build_job(arguments("--seeds", "1234,2025,31415", "--parallelism", "2"))
    assert job["taskGroups"][0]["taskCount"] == 3
    assert job["taskGroups"][0]["parallelism"] == 2
    for value in ("", "1,1", "-1", "4294967296", "one"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_seeds(value)
