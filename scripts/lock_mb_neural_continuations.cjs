// Freeze a prospective 8-by-8 test for disagreement training on Sketch5.
const fs = require("node:fs");
const path = require("node:path");
const { createHash } = require("node:crypto");
const root = path.resolve(__dirname, "..");
const study = "sketch5-mb-neural-continuations";
const out = path.join(root, "results", study, "rosters.json");
const hash = data => createHash("sha256").update(data).digest("hex");
const salt = "neural-continuations-dec03-v1:";
const bank = ".cache/vgcbench-external/source/teams/reg_mb";
const { Teams, TeamValidator, Dex } = require(path.join(root, ".cache/vgcbench-external/showdown/dist/sim"));
const first = require("../results/sketch5-mb-policy-iteration/protocol.json");
const validator = new TeamValidator(first.format);
const read = p => fs.readFileSync(path.resolve(root, p));
const parse = p => Teams.import(read(p).toString());
const species = team => team.map(s => Dex.species.get(s.species).baseSpecies);
const bankFiles = fs.readdirSync(path.join(root, bank)).filter(f => /^MB\d+\.txt$/.test(f));
const byId = new Map(bankFiles.map(f => [path.basename(f, ".txt"), path.join(bank, f)]));
const earlier = new Set([first.custom]);
const protocols = {};
for (const dir of fs.readdirSync(path.join(root, "results")).sort()) {
  const file = "results/" + dir + "/protocol.json";
  if (dir === study || !fs.existsSync(path.join(root, file))) continue;
  const data = read(file);
  protocols[file] = hash(data);
  for (const ref of data.toString().match(/\bMB\d+\b/g) || []) {
    if (byId.has(ref)) earlier.add(byId.get(ref));
  }
}
const previous = "results/sketch5-mb-potential-ppo/rosters.json";
const held = JSON.parse(read(previous));
protocols[previous] = hash(read(previous));
for (const file of [...held.excluded,...held.test_a,...held.test_b]) earlier.add(file);
const excluded = [...earlier].sort();
const prior = excluded.map(x => species(parse(x)));
const selected = [], seen = [];
const overlap = (a,b) => a.filter(x => b.includes(x)).length;
const eligible = [...byId.values()].filter(x => !earlier.has(x)).sort((a,b) => hash(salt+a).localeCompare(hash(salt+b)));
for (const f of eligible) {
  const team = parse(f), sp = species(team);
  if (team.length !== 6 || !team.every(s => s.moves.length === 4 && s.ability && s.nature && s.item)) continue;
  if ([...prior, ...seen].some(old => overlap(sp,old)>3) || validator.validateTeam(team)?.length) continue;
  selected.push(f); seen.push(sp);
  if (selected.length === 16) break;
}
if (selected.length !== 16) throw Error("Found "+selected.length+" eligible fresh rosters");
const spec = {format:first.format, salt, protocols, excluded, test_a:selected.slice(0,8), test_b:selected.slice(8),
  sha256:Object.fromEntries(selected.map(f => [f,hash(read(f))])),
  max_overlap_with_earlier:Math.max(...seen.flatMap(t => prior.map(u => overlap(t,u)))),
  max_overlap_with_fresh:Math.max(...seen.flatMap((t,i) => seen.slice(i+1).map(u => overlap(t,u))))};
const body = JSON.stringify(spec,null,2)+"\n";
fs.mkdirSync(path.dirname(out),{recursive:true});
if (fs.existsSync(out)) { if (fs.readFileSync(out,"utf8") !== body) throw Error("Roster lock mismatch"); }
else fs.writeFileSync(out,body,{flag:"wx"});
console.log(selected.map(x => path.basename(x,".txt")).join(" "), "earlier excluded",excluded.length);
