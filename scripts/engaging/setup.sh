#!/usr/bin/env bash
# One-time setup of the project on MIT ORCD Engaging (run on a login node).
set -euo pipefail
cd ~/pokemon-battle-rl
export PATH="$HOME/.local/bin:$PATH"

echo "=== uv"
command -v uv >/dev/null || python3 -m pip install --user --quiet uv
uv --version

echo "=== npm (conda nodejs, only used to fetch the pinned Node)"
if [ ! -x "$HOME/.local/npm-env/bin/npm" ]; then
    CONDA_PKGS_DIRS="$HOME/.cache/conda-pkgs" conda create -y -q -p "$HOME/.local/npm-env" -c conda-forge nodejs=22 >/dev/null
fi
export PATH="$PATH:$HOME/.local/npm-env/bin"
npm --version

echo "=== project simulator + pinned Node"
python3 scripts/setup_simulator.py

echo "=== Python environment"
uv sync --locked --group analysis

echo "=== benchmark simulator"
cache="$PWD/.cache/vgcbench-external"
ln -sfn "$PWD/.cache/pokemon-showdown/node_modules" "$cache/showdown/node_modules"
(cd "$cache/showdown" && ../../node-runtime/node_modules/node/bin/node build)

echo "=== weights"
.venv/bin/python scripts/restore_mb_planner_weights.py

echo "=== tests"
PYTHONPATH="$cache/packages:$cache/source" .venv/bin/python -m pytest -q 2>&1 | tail -3
echo "=== setup finished"
