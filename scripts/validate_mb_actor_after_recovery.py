"""Apply the same speculative-world compatibility used in PPO collection to validation."""
import argparse
from pathlib import Path
from unittest.mock import patch

import eval_mb_natural_actor_ppo as primary
import mb_ppo_shortlist as placement
import resume_mb_actor_pass as recovery


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track", choices=("primary", "placement"))
    parser.add_argument("--jobs", type=int, required=True)
    args = parser.parse_args()
    study = primary.study
    study.data.init()
    exp = primary if args.track == "primary" else placement
    dest = study.OUT if args.track == "primary" else placement.OUT
    sources = [Path(__file__), Path(recovery.__file__), Path(recovery.targets.__file__), Path(recovery.recovered.__file__), study.OUT/"pass-recovery.json",
               Path(exp.__file__)]
    study.league.write_locked(dest / "validation-compatibility.json", dict(
        sources={str(p.relative_to(study.data.ROOT)): study.league.v1.filehash(p) for p in sources},
        scope="Use the training worker's checked fallback for undefined speculative BC continuations. All real games retain their assigned seeds, teams, native preview and terminal outcome."))
    with patch.object(study, "init", recovery.init):
        exp.select(args.jobs)

