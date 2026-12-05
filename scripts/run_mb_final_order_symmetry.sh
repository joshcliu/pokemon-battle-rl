#!/usr/bin/env bash
# Run from the Sketch5 checkout after the original terminal-override controls.
set -euo pipefail
eval "$(grep -m1 '^export PYTHONPATH=' runs/sketch5-mb-gap-ppo/launch.sh)"
.venv/bin/python -u - <<'PY'
from pathlib import Path
from drive_mb_natural_actor_recovery import stage

root = Path("runs/sketch5-mb-final-order-symmetry")
root.mkdir(parents=True, exist_ok=True)
script = "mb_final_order_symmetry.py"
stage(root, "lock", script, "lock")
stage(root, "games", script, "games", "--jobs", "28")
assert int(Path("runs/sketch5-mb-terminal-override/controls.status").read_text()) == 0
stage(root, "select", script, "select")
stage(root, "screen", "screen_mb_final_order_symmetry.py", "--jobs", "48")
stage(root, "report", script, "report")
PY

