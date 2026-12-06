"""Frozen cohort extension; training remains the original Experiment 10 code."""

EXPERIMENT_ID = 12
EXPERIMENT_NAME = "deep_cfr_paper_fhp_72h_additional_seeds"
PARENT_EXPERIMENT_ID = 10
ORIGINAL_SEED = 1234
ADDITIONAL_SEEDS = (2025, 31415, 27182, 16180)
COMPLETE_COHORT_SEEDS = (ORIGINAL_SEED, *ADDITIONAL_SEEDS)
TRAINING_HOURS = 72.0
ORIGINAL_RUN_ID = "fhp-exp10-paper-72h-20261206-171505"
ORIGINAL_RUN_URI = (
    "gs://clever-overview-399515-fhp-deep-cfr-results/" + ORIGINAL_RUN_ID
)
SOURCE_ARCHIVE_URI = ORIGINAL_RUN_URI + "/source/source.tar.gz"
SOURCE_ARCHIVE_SHA256 = "8638340ae4037344c4862ddc1b0669b1f7738047975a7e5903d98ead8ebdc21c"
REFERENCE_ENVIRONMENT_URI = (
    ORIGINAL_RUN_URI + "/seed_1234/environment_requirements.txt"
)
TRAINING_MODULE = "experiments.fhp.deep_cfr_paper_fhp_72h.run"


def cohort_metadata():
    """Stable across tasks and resumed subsets; identifies the analysis cohort."""
    return {
        "experiment_id": EXPERIMENT_ID,
        "experiment_name": EXPERIMENT_NAME,
        "parent_experiment_id": PARENT_EXPERIMENT_ID,
        "original_run_id": ORIGINAL_RUN_ID,
        "original_seed": ORIGINAL_SEED,
        "original_seed_results_uri": ORIGINAL_RUN_URI + "/seed_1234/",
        "additional_seeds": list(ADDITIONAL_SEEDS),
        "complete_cohort_seeds": list(COMPLETE_COHORT_SEEDS),
        "training_hours_per_seed": TRAINING_HOURS,
        "training_module": TRAINING_MODULE,
        "initialization": "independent fresh learner for each additional seed",
    }
