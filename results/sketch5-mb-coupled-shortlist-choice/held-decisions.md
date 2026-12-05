# Can the final policy recognize a useful offer?

These 64 positions came from 64 separate games on held tournament rosters, split equally between the two search champions. Each chosen command and the original fallback received the same six simulator draws. The independent chooser used three draws to choose and the other three to score, averaged over every balanced split. This diagnostic reuses the held boards from the earlier proposal study. The 128 full games are the prospective comparison.

| Training | Changed physical command | Actual chooser gain over fallback, points [95%] | Same offer, independent simulator chooser, points [95%] |
|---|---:|---:|---:|
| Separate | 27 / 64 | -1.82 [-6.25, +2.60] | +1.61 [-0.94, +4.66] |
| Joint | 25 / 64 | -1.30 [-5.21, +2.34] | +0.62 [-1.98, +3.75] |

Joint minus separate training with the actual chooser was +0.52 [-1.82, +3.12] points. Holding the chooser rule fixed to the independent simulation comparison changed the estimate to -0.99 [-3.78, +1.67] points.

[Every physical choice, roster pair and terminal difference](held-decisions.json) · [Fresh full-game comparison](README.md)
