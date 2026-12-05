"""Run the registered joint-credit trainer directly, preserving the locked study source."""
from pathlib import Path
import mb_first_joint_credit as trial

if __name__ == "__main__":
    trial.data.init()
    trial.league.write_locked(trial.OUT/"fit-entrypoint.json", dict(
        error="The fit CLI dispatch resolved to the imported first-disagreement module.",
        function="mb_first_joint_credit.train",
        hashes=trial.study.h.j.manifest([Path(__file__), Path(trial.__file__), trial.OUT/"inputs.json"])))
    trial.train()

