const decoder = require("./league_reply_decode.cjs");
let totals = new Map();
let count = 0;
function reset() {
  totals = new Map();
  count = 0;
}
function choose(b, options, key, uniform, mode) {
  if (mode !== "modal") throw Error("The payoff critic requires the frozen modal decoder");
  const dist = decoder.distribution(options);
  const total = dist.reduce((z, row) => z + row.p, 0);
  if (total > 0) {
    count++;
    for (const row of dist) totals.set(row.cmd, (totals.get(row.cmd) || 0) + row.p / total);
  }
  for (const row of dist) {
    if (b.choose("p2", row.cmd)) {
      b.p2.predictedReply = row.cmd;
      return true;
    }
  }
  return false;
}
function result() {
  const sorted = [...totals].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  return {worlds: count, top: sorted.slice(0, 2).map(([order, mass]) => [order, mass / count])};
}
module.exports = {reset, choose, result};

