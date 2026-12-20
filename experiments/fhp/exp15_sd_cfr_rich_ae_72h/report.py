"""Training throughput only; playing-strength evaluation is a separate stage."""
from experiments.fhp.exp2_sd_cfr_24h.report import main
from . import config

if __name__ == "__main__":
    main(experiment=config)
