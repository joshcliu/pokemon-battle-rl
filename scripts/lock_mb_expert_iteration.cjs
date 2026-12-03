// Draw the third prospective test pool for expert iteration, before any candidate is frozen.
// Same rules as lock_mb_opponent_search.cjs, with every earlier roster (training, development
// and both retired confirmation pools) excluded and every set required to hold an item.
const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const root = path.resolve(__dirname, "..");
const first = require("../results/sketch5-mb-policy-iteration/protocol.json");
const second = require("../results/sketch5-mb-opponent-search/protocol.json");
const {Teams, TeamValidator, Dex} = require(path.join(root, ".cache/vgcbench-external/showdown/dist/sim"));
const validator = new TeamValidator(first.format);
const hash = x => createHash("sha256").update(x).digest("hex");
const bank = ".cache/vgcbench-external/source/teams/reg_mb";
const bytes = p => fs.readFileSync(path.join(root, p));
const sets = p => Teams.import(bytes(p).toString());
const species = t => t.map(s => Dex.species.get(s.species).baseSpecies);
const earlier = [...Object.keys(first.hashes), ...Object.keys(second.fresh_roster_sha256)];
const used = earlier.map(p => species(sets(p)));
const names = fs.readdirSync(path.join(root, bank)).filter(n => /^MB\d+\.txt$/.test(n))
  .map(n => path.join(bank, n))
  .sort((a, b) => hash("expert-iteration-v3:" + a).localeCompare(hash("expert-iteration-v3:" + b)));
const picked = [];
const overlap = (a, b) => a.filter(x => b.includes(x)).length;
for (const file of names) {
  if (earlier.includes(file)) continue;
  const roster = sets(file), mons = species(roster);
  if (used.some(x => overlap(x, mons) > 3) || picked.some(x => overlap(x.mons, mons) > 3)) continue;
  if (roster.length !== 6 || !roster.every(s => s.moves.length === 4 && s.ability && s.nature && s.item)) continue;
  if (validator.validateTeam(roster)?.length) continue;
  picked.push({file, mons});
  if (picked.length === 16) break;
}
if (picked.length !== 16) throw Error("Only " + picked.length + " eligible fresh rosters");
const files = picked.map(x => x.file);
const spec = {
  previous_protocol_sha256: hash(bytes("results/sketch5-mb-opponent-search/protocol.json")),
  second_confirmation_retired: true, format: first.format, training_seeds: first.training_seeds,
  own_train: first.own_train, foe_train: first.foe_train,
  development_a: first.validation_a, development_b: first.validation_b,
  confirmation_a: files.slice(0, 8), confirmation_b: files.slice(8), custom: first.custom,
  fresh_roster_sha256: Object.fromEntries(files.map(f => [f, hash(bytes(f))])),
  max_species_overlap_with_earlier_rosters: Math.max(...picked.flatMap(x => used.map(t => overlap(t, x.mons)))),
  max_species_overlap_within_round: Math.max(...picked.flatMap((x, i) => picked.slice(i + 1).map(y => overlap(x.mons, y.mons)))),
  selection: "Develop on the original development 4-by-8 only (2,048 paired games, Engaging). Candidate = the expert-iteration round (1-3) whose planner wins the most development games; ties go to the earlier round. It must beat the round-0 reply-deep replay on the same machine by at least 1 point, otherwise report a miss without scoring. Freeze the selected round's policies, values and code before scoring the reserved 8-by-8 test.",
  test: "Score all 128 ordered pairs, 16 games per training seed, four seeds, balanced seats. Score the original custom roster separately against all 16. On every game also play the frozen reply-deep planner (incumbent control) and the original sampled battle PPO (native baseline), and evaluate against the independent PPO opponent. Report crossed roster, seed and game intervals, including a miss.",
  simulation_bases: {primary: 990000000, custom: 991000000, transfer: 992000000}
};
const out = path.join(root, "results/sketch5-mb-expert-iteration/protocol.json");
fs.mkdirSync(path.dirname(out), {recursive: true});
const data = JSON.stringify(spec, null, 2) + "\n";
if (fs.existsSync(out)) { if (fs.readFileSync(out, "utf8") !== data) throw Error("Different protocol already locked"); }
else fs.writeFileSync(out, data, {flag: "wx"});
console.log(files.map(x => path.basename(x, ".txt")).join(" "),
  spec.max_species_overlap_with_earlier_rosters, spec.max_species_overlap_within_round);
