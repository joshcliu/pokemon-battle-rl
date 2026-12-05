"""Advance a public-response prior only if it predicts commands and improves validation branch decisions."""
import json
import numpy as np
import mb_reply_conditioned_prior as prior
from eval_mb_seventy import evaluate

if __name__=="__main__":
    prior.base.init()
    seeds=prior.base.parent.SEEDS
    checks=[json.loads((prior.replies.data.OUT/f"fit-{s}.json").read_text()) for s in seeds]
    weights=[json.loads(prior.weights(s).read_text()) for s in seeds]
    prediction=float(np.mean([r["reference_log_loss"]-r["epochs"][-1]["log_loss"] for r in checks]))
    gain=float(np.mean([r["branch_gain_vs_context"] for r in weights]))
    advance=prediction>0 and gain>0
    prior.base.league.write_locked(prior.replies.data.OUT/"screen-decision.json",dict(
        mean_reduction_in_reply_log_loss=prediction,mean_branch_win_gain=gain,advance=advance,
        rule="Advance if both validation reply log loss improves on slot frequencies and joint-command choices improve mean branch outcome over the contextual head."))
    print("validation",prediction,gain,"advance",advance,flush=True)
    if advance:
        from eval_mb_seventy import main
        import sys
        sys.argv=[sys.argv[0],"--arms","reply","--jobs","16"]
        main()

