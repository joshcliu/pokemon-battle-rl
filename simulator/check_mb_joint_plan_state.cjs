// Compare the planner's public reconstruction with live Showdown move requests.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { Battle } = require(path.resolve(process.argv[2], "dist/sim"));
const [parentFile, outDir] = process.argv.slice(3).map(p => path.resolve(p));
const original = fs.readFileSync(parentFile, "utf8");
const protect = 'duration:2,\n                                        counter:Math.min(729,3 ** (visible.protect+1))';
const hazards = '      if(!["tailwind","reflect","lightscreen","auroraveil","safeguard","mist"].includes(cond)) continue;';
function replaceOne(source, before, after) {
  assert.equal(source.split(before).length, 2);
  return source.replace(before, after);
}
fs.mkdirSync(outDir, {recursive:true});
const variants = {original: require(parentFile)};
for (const arm of ["streak", "hazards", "both"]) {
  let source = original;
  if (arm !== "hazards") source = replaceOne(source, protect, 'duration:1,\n                                        counter:Math.min(729,3 ** visible.protect)');
  if (arm !== "streak") source = replaceOne(source, hazards, [
    '      if (cond === "stealthrock" || cond === "spikes") {',
    '        const state = {id:cond, target:side};',
    '        if (cond === "spikes") {',
    '          if (![1,2,3].includes(amount)) throw Error("Invalid public Spikes layers");',
    '          state.layers = amount;',
    '        }',
    '        side.sideConditions[cond] = b.initEffectState(state);',
    '        continue;',
    '      }', hazards].join("\n"));
  const dest = path.join(outDir,arm+".cjs");
  if (fs.existsSync(dest)) assert.equal(fs.readFileSync(dest,"utf8"),source);
  else fs.writeFileSync(dest,source,{flag:"wx"});
  variants[arm] = require(dest);
}
function mon(species, ability, moves) {
  return {species,ability,moves,nature:"Serious",level:50};
}
const teams = [
  [mon("Garchomp","Rough Skin",["Protect","Swords Dance"]),mon("Gardevoir","Synchronize",["Calm Mind"]),mon("Snorlax","Thick Fat",["Amnesia"]),mon("Umbreon","Synchronize",["Calm Mind"])],
  [mon("Garchomp","Rough Skin",["Stealth Rock","Swords Dance"]),mon("Skarmory","Sturdy",["Spikes","Iron Defense"]),mon("Snorlax","Thick Fat",["Amnesia"]),mon("Umbreon","Synchronize",["Calm Mind"])]
];
function choose(b, a, c) {
  assert.ok(b.choose("p1",a),a);
  assert.ok(b.choose("p2",c),c);
}
function start(seed) {
  const b = new Battle({formatid:"gen9championsvgc2026regmb", seed:[7,2,4,seed]});
  for (let i=0;i<2;i++) b.setPlayer("p"+(i+1),{name:"P"+i, team:teams[i]});
  choose(b,"team 1234","team 1234");
  return b;
}
function visible(p,streak) {
  return {name:p.name,species:p.species.id,ability:p.ability,item:p.item,moves:p.moveSlots.map(s=>s.id),
    pp:p.moveSlots.map(s=>s.pp),hp:p.hp/p.maxhp,status:p.status,boosts:p.boosts,
    stats:{...p.storedStats,hp:p.maxhp},first:false,protect:streak,last:p.lastMove?.id||""};
}
function project(b, streak) {
  const sides=b.sides.map((s,j)=>s.pokemon.map((p,i)=>visible(p,j===0 && i===0?streak:0)));
  return {turn:b.turn,own:sides[0].slice(0,2),foe:sides[1].slice(0,2),bench:sides.map(s=>s.slice(2)),
    sides:b.sides.map(s=>Object.fromEntries(Object.entries(s.sideConditions).map(([id,c])=>[id,id==="spikes"?c.layers:1]))),
    vacancies:0,unknown:[],weather:{},field:{}};
}
function state(b) {
  const c=b.p1.active[0].volatiles.stall;
  return {counter:c?.counter||0,duration:c?.duration||0,rocks:Boolean(b.p1.sideConditions.stealthrock),
          layers:b.p1.sideConditions.spikes?.layers||0};
}
function switchLoss(b) {
  const reserve=b.p1.pokemon[2];
  const hp=reserve.hp;
  choose(b,"switch 3,move 1","move 2,move 2");
  return hp-reserve.hp;
}
const results = [];
let repeated=false;
for (let seed=1;seed<=100&&!repeated;seed++) {
  const b=start(seed);
  choose(b,"move 1,move 1","move 1,move 1");
  for (const streak of [1,2]) {
    if (streak===2) {
      choose(b,"move 1,move 1","move 2,move 1");
      if (!b.p1.active[0].volatiles.stall) break;
      repeated=true;
    }
    const live=state(b);
    assert.deepEqual(live,{counter:3**streak,duration:1,rocks:true,layers:streak});
    const pos=project(b,streak), worlds={};
    for (const [arm,helper] of Object.entries(variants)) {
      const world=helper.world(pos,"joint-state-native-probe",null);
      const summary=state(world);
      const fixesProtect=["streak","both"].includes(arm);
      const fixesHazards=["hazards","both"].includes(arm);
      assert.equal(summary.counter,fixesProtect?live.counter:3*live.counter);
      assert.equal(summary.duration,fixesProtect?live.duration:2);
      assert.equal(summary.rocks,fixesHazards);
      assert.equal(summary.layers,fixesHazards?live.layers:0);
      const switchDamage=switchLoss(world);
      worlds[arm]={...summary,switchDamage};
      world.destroy();
    }
    const copy=Battle.fromJSON(b.toJSON());
    const nativeDamage=switchLoss(copy);copy.destroy();
    assert.ok(nativeDamage>0);
    for (const arm of ["hazards","both"]) assert.equal(worlds[arm].switchDamage,nativeDamage);
    for (const arm of ["original","streak"]) assert.equal(worlds[arm].switchDamage,0);
    if (seed===1||streak===2) results.push({seed,streak,live,nativeDamage,worlds});
  }
  b.destroy();
}
assert.ok(repeated);
process.stdout.write(JSON.stringify(results)+"\n");

