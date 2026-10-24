"""Full-capacity rich replay/archive check on the cloud smoke VM."""
from deep_cfr_poker.sd_cfr_structured import StructuredSingleDeepCFRSolver
from deep_cfr_poker.rich_ae import ENCODER_ID
from experiments.fhp.exp2_sd_cfr_24h.stress import main

class RichSolver(StructuredSingleDeepCFRSolver):
    def __init__(self, **kwargs):
        super().__init__(feature_encoder_id=ENCODER_ID, **kwargs)

if __name__ == "__main__":
    main(solver_class=RichSolver)
