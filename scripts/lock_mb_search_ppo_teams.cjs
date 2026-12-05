const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const root = path.resolve(__dirname, "..");
const {Teams, TeamValidator, Dex} = require(path.join(root, ".cache/vgcbench-external/showdown/dist/sim"));
const read = f => fs.readFileSync(path.join(root, f), "utf8");
const load = f => JSON.parse(read(f));
const hash = x => createHash("sha256").update(x).digest("hex");
const dev = load("results/sketch5-mb-benchmark-v1/development.json");
const reserved = load("results/sketch5-mb-benchmark-v1/rosters.json");
const protectedFiles = [...new Set([...dev.a,...dev.b,...reserved.test_a,...reserved.test_b])];
const species = team => team.map(s=>Dex.species.get(s.species).baseSpecies);
const protectedTeams = protectedFiles.map(f=>species(Teams.import(read(f))));
const validator = new TeamValidator(dev.format);
const bank = ".cache/vgcbench-external/source/teams/reg_mb";
const paths=fs.readdirSync(path.join(root,bank)).filter(f=>/^MB\d+\.txt$/.test(f)).sort().map(f=>path.join(bank,f));
const rosters=[], seen=new Set();
for (const file of paths){
  if(protectedFiles.includes(file))continue;
  const team=Teams.import(read(file)), mons=species(team);
  if(team.length!==6 || !team.every(s=>s.moves.length===4 && s.ability && s.nature && s.item))continue;
  if(protectedTeams.some(t=>mons.filter(x=>t.includes(x)).length>4))continue;
  const key=hash(Teams.pack([...team].sort((a,b)=>a.species.localeCompare(b.species))));
  if(seen.has(key) || validator.validateTeam(team)?.length)continue;
  seen.add(key); rosters.push(file);
}
if(rosters.length<64)throw Error("Insufficient eligible tournament rosters: "+rosters.length);
const folder=path.join(root,"results/sketch5-mb-search-policy-ppo");
fs.mkdirSync(folder,{recursive:true});
const file=path.join(folder,"teams.json");
const out=JSON.stringify({format:dev.format,rosters,sha256:Object.fromEntries(rosters.map(f=>[f,hash(read(f))])),excluded:protectedFiles},null,2)+"\n";
if(fs.existsSync(file)){if(fs.readFileSync(file,"utf8")!==out)throw Error("Changed roster lock");}
else fs.writeFileSync(file,out,{flag:"wx"});
console.log(rosters.length,"legal training teams");

