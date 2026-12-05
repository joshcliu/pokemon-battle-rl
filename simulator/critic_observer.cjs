// Attach a read-only learner-channel observer to the byte-locked reply simulator.
// The original program, including its PRNG and outcome scorer, stays in the manifest.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const readline = require("node:readline");
const {compileFunction} = require("node:vm");
const {extractChannelMessages} = require(process.argv[2] + "/dist/sim/battle");
const filename = path.join(__dirname, "public_reply_search.cjs");
const original = fs.readFileSync(filename, "utf8");
if (crypto.createHash("sha256").update(original).digest("hex") !==
    "19991553cc2596e70abb3480cbbf57b8312e6b0a4f71ef8234444d99e2d40dd9") {
  throw Error("Frozen reply simulator changed");
}

let frames, ids;
function observe(battle, start, parent) {
  const events = extractChannelMessages(battle.log.slice(start).join("\n"), [1])[1];
  const request = battle.p1.activeRequest || null;
  const record = JSON.stringify([parent, events, request]);
  if (!ids.has(record)) {
    frames.push(record);
    ids.set(record, frames.length);
  }
  return ids.get(record);
}

const body = original.slice(0, original.indexOf("const input=readline.createInterface"))
  .replace('c.resetRNG(words(key+"turn"));',
    'let cursor=c.log.length, parent=0; c.resetRNG(words(key+"turn"));')
  .replace(': snapshot(c);', `: (() => {
    parent=observe(c,cursor,parent); cursor=c.log.length;
    return {state:snapshot(c), frame:parent};
  })();`);
const forecast = compileFunction(body + "\nreturn forecast;", ["require", "process", "observe"],
  {filename})(require, process, observe);
readline.createInterface({input:process.stdin}).on("line", line => {
  try {
    frames = []; ids = new Map();
    const worlds = forecast(JSON.parse(line));
    process.stdout.write(JSON.stringify({worlds, frames})+"\n");
  } catch (err) {
    process.stdout.write(JSON.stringify({error:err.stack})+"\n");
  }
});
