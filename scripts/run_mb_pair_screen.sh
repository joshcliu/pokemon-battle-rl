#!/usr/bin/env bash
# Resume either stage by rerunning this driver after resolving its recorded failure.
set -euo pipefail
r=runs/sketch5-mb-pair-ppo
o=results/sketch5-mb-pair-ppo
eval "$(grep -m1 '^export PYTHONPATH=' runs/sketch5-mb-gap-ppo/launch.sh)"
py=.venv/bin/python
wait_for() {
    while [[ ! -f "$r/$1.status" ]]; do sleep 15; done
    [[ "$(cat "$r/$1.status")" == 0 ]]
}
stage() {
    local name=$1
    shift
    if [[ -f "$r/$name.status" && "$(cat "$r/$name.status")" == 0 ]]; then return; fi
    local rc=0
    "$@" >"$r/$name.log" 2>&1 || rc=$?
    echo "$rc" >"$r/$name.status"
    return "$rc"
}
wait_for train16
stage eval16 "$py" -u scripts/eval_mb_pair_ppo.py --steps 16384 --jobs 56
if "$py" -c "import json,sys;sys.exit(not json.load(open('$o/screen-16384.json'))['passed'])"; then
    stage train65 "$py" -u scripts/train_mb_pair_ppo.py --steps 65536 --jobs 64
    stage eval65 "$py" -u scripts/eval_mb_pair_ppo.py --steps 65536 --jobs 56
fi
wait_for tactics
stage probe16 "$py" -u scripts/tactical_mb_pair_ppo.py --report 16384
if [[ -f "$o/screen-65536.json" ]]; then
    stage probe65 "$py" -u scripts/tactical_mb_pair_ppo.py --report 65536
fi

