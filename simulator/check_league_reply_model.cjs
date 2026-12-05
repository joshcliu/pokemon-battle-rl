// Compare the deployed JavaScript scorer against independently loaded PyTorch weights.
const fs = require("node:fs");
const {world, options} = require(process.argv[3]);
const scorer = require("./league_reply_features.cjs");
const p = JSON.parse(fs.readFileSync(0, "utf8"));
scorer.setModel(p.model);
const rows = [];
for (const [i, belief] of p.beliefs.entries()) {
  const b = world(p.position, p.key + "-" + i, belief);
  try {
    for (const slot of [0, 1]) {
      for (const o of options(b, b.p2, slot)) {
        const token = scorer.token(belief, slot, o);
        if (token === null) continue;
        rows.push([scorer.features(b, b.p2, slot, o), belief.logits[slot][token],
                   scorer.adjusted(b, b.p2, slot, o, token, belief)]);
      }
    }
  } finally { b.destroy(); }
}
process.stdout.write(JSON.stringify(rows));

