#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = sketch5
eval "$(grep -m1 '^export PYTHONPATH=' runs/sketch5-mb-gap-ppo/launch.sh)"
s=runs/sketch5-mb-neural-continuations
o=results/sketch5-mb-neural-continuations
trap 'echo $? > "$s/status"' EXIT
date -Is
.venv/bin/python -u scripts/mb_neural_continuations.py --smoke --jobs 4
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p = Path('runs/sketch5-mb-neural-continuations/smoke')
for d in (0,1):
    a,b = [json.loads((p / f'2-0-{d}-{mode}.json').read_text()) for mode in ('heuristic','neural')]
    assert b['audited'] > 0 and min(b['continuation_counts'].values()) > 0
    assert a['opening_audit'] == b['opening_audit']
PY
sha256sum "$o"/{protocol.md,rosters.json} scripts/{mb_neural_continuations.py,lock_mb_neural_continuations.cjs,report_mb_neural_continuations.py,run_mb_neural_continuations.sh,mb_expert_iteration.py} simulator/{public_reply_search,neural_continuations}.cjs runs/sketch5-mb-expert-iteration/round-2/{policy-*.pt,value-*.npy} > "$o/protocol.sha256"
.venv/bin/python -u scripts/mb_neural_continuations.py --jobs "${CONTINUATION_JOBS:-24}"
.venv/bin/python -u scripts/report_mb_neural_continuations.py
date -Is

