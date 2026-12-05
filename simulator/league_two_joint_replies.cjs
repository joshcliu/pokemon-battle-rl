const {distribution} = require("./league_reply_decode.cjs");

function choose(battle, choices, key, uniform) {
  const joint = distribution(choices);
  if (!joint.length) return false;
  const split = key.lastIndexOf("-");
  const base = key.slice(0, split);
  const world = Number(key.slice(split + 1));
  const ordinal = world < 3 ? world : world - 1;
  const stratum = (ordinal + Math.floor(6 * uniform(base + "-top-two-rotation"))) % 6;
  const quantile = (stratum + uniform(base + "-top-two-offset")) / 6;
  const first = joint.length === 1 || quantile < joint[0].p / (joint[0].p + joint[1].p);
  const ordered = first ? joint : [joint[1], joint[0], ...joint.slice(2)];
  for (const option of ordered) {
    if (battle.choose("p2", option.cmd)) {
      battle.p2.predictedReply = option.cmd;
      return true;
    }
  }
  return false;
}

module.exports = {choose};

