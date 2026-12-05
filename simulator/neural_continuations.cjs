// Keep the original world builder, first reply, RNG, and leaf encoding byte-for-byte.
const readline = require("node:readline");
const {Battle} = require(process.argv[2] + "/dist/sim");
const {extractChannelMessages} = require(process.argv[2] + "/dist/sim/battle");
const {world, words, learnedReply, chooseModeledMove, snapshot, forecast} = require(process.argv[3]);
let branches = [];
let width, samples;

function value(b) {
  return b.ended ? (b.winner === "Us" ? 1 : b.winner === "Them" ? 0 : .5) : snapshot(b);
}

function start(input) {
  if (branches.length) throw Error("Unfinished forecast");
  width = input.orders.length;
  samples = input.beliefs.length;
  for (const [rep, belief] of input.beliefs.entries()) {
    const key = input.key + "-" + rep;
    const b = world(input.position, key, belief);
    if (!(rep % 4 !== 3 && learnedReply(b, belief, key)) && !chooseModeledMove(b, b.p2, key, .2)) {
      b.destroy();
      continue;
    }
    const serial = JSON.stringify(b.toJSON());
    for (const [index, order] of input.orders.entries()) {
      const c = Battle.fromJSON(serial);
      const from = c.log.length;
      c.resetRNG(words(key + "turn"));
      if (!c.choose("p1", order)) { c.destroy(); break; }
      branches.push({c, rep, index, from, step: 1, phase: 0, trace: [value(c)]});
    }
    b.destroy();
  }
}

function exchange(actions) {
  for (const [index, choices] of Object.entries(actions)) {
    const t = branches[Number(index)], b = t.c, state = b.requestState;
    const pending = b.sides.filter(s => !s.isChoiceDone());
    if (pending.length !== Object.keys(choices).length) throw Error("Incomplete simultaneous choice");
    let retry = false;
    for (const side of pending) {
      const command = choices[side.id];
      let unavailable = false;
      b.send = (type, data) => {
        if (type === "sideupdate" && String(data).startsWith(side.id + "\n|error|[Unavailable choice]")) unavailable = true;
      };
      if (!command) throw Error("Missing command");
      if (!b.choose(side.id, command)) {
        if (unavailable && side.activeRequest?.update) {
          // Showdown privately revealed a trap or disable. Keep the rival's
          // committed order and send only the revised request to this player.
          retry = true;
          continue;
        }
        throw Error("Continuation rejected: " + side.id + " " + state + " " + command + " " + side.choice.error);
      }
    }
    t.phase++;
    if (state === "move" && !retry) {
      t.trace.push(value(b)); t.step++; t.phase = 0;
    }
    if (t.phase > 12) throw Error("Replacement phase stalled");
  }

  const requests = [];
  branches.forEach((t, id) => {
    const b = t.c;
    if (b.ended) while (t.trace.length < 3) t.trace.push(value(b));
    if (t.trace.length === 3) return;
    const channels = extractChannelMessages(b.log.slice(t.from).join("\n"), [1, 2]);
    t.from = b.log.length;
    const frames = {};
    for (const [j, side] of b.sides.entries()) {
      frames[side.id] = {events: channels[j + 1], request: side.isChoiceDone() ? null : side.activeRequest};
    }
    requests.push({id, world:t.rep, candidate:t.index, step:t.step, phase:t.phase, frames});
  });
  if (requests.length) return {requests};
  const worlds = [];
  for (let rep=0; rep<samples; rep++) {
    const group = branches.filter(t => t.rep === rep);
    if (group.length === width) worlds.push(group.map(t => t.trace));
  }
  for (const t of branches) t.c.destroy();
  branches = [];
  return {worlds};
}

readline.createInterface({input:process.stdin}).on("line", line => {
  try {
    const packet = JSON.parse(line);
    if (packet.heuristic) {
      process.stdout.write(JSON.stringify({worlds:forecast(packet)}) + "\n");
      return;
    }
    if (packet.orders) start(packet);
    process.stdout.write(JSON.stringify(exchange(packet.actions || {})) + "\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({error:error.stack}) + "\n");
  }
});
