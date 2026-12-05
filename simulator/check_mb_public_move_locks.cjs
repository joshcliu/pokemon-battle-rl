// Compare requests from reconstructed worlds with actual Showdown Choice Scarf and Encore requests.
const assert = require("node:assert/strict");
const path = require("node:path");
const {Battle}=require(path.resolve(process.argv[2],"dist/sim"));
const helpers=process.argv.slice(3).map(p=>require(path.resolve(p)));
const mon=(species,ability,moves,item="")=>({species,ability,moves,item,level:50,nature:"Serious"});
const roster=[
  [mon("Garchomp","Rough Skin",["Dragon Claw","Earthquake","Protect","Swords Dance"],"Choice Scarf"),
   mon("Snorlax","Thick Fat",["Amnesia","Rest","Protect","Body Slam"]),mon("Umbreon","Synchronize",["Calm Mind"]),mon("Tauros","Anger Point",["Protect"])],
  [mon("Whimsicott","Prankster",["Encore","Protect","Tailwind"]),mon("Gardevoir","Synchronize",["Calm Mind"]),
   mon("Snorlax","Thick Fat",["Amnesia"]),mon("Dondozo","Unaware",["Protect"])]
];
function both(b,a,c){assert.ok(b.choose("p1",a),a);assert.ok(b.choose("p2",c),c);}
function open(){
  const b=new Battle({formatid:"gen9championsvgc2026regmb",seed:[5,3,7,23]});
  roster.forEach((team,i)=>b.setPlayer("p"+(i+1),{name:"P"+i,team}));both(b,"team 1234","team 1234");return b;
}
function visible(p){
  return {name:p.name,species:p.species.id,ability:p.ability,item:p.item,moves:p.moveSlots.map(s=>s.id),
    pp:p.moveSlots.map(s=>s.pp),hp:p.hp/p.maxhp,status:p.status,boosts:p.boosts,first:!p.activeMoveActions,
    stats:{...p.storedStats,hp:p.maxhp},baseSpeed:p.species.baseStats.spe,last:p.lastMove?.id||"",protect:0};
}
function snapshot(b){
  const t=b.sides.map(s=>s.pokemon.map(visible));
  return {turn:b.turn,own:t[0].slice(0,2),foe:t[1].slice(0,2),bench:t.map(z=>z.slice(2)),
    unknown:[],vacancies:0,weather:{},field:{},sides:[{},{}]};
}
function moves(b,i){return b.p1.activeRequest.active[i].moves.filter(x=>!x.disabled).map(x=>x.id).sort();}
const b=open();
both(b,"move dragonclaw 2,move amnesia","move protect,move calmmind");
both(b,"move dragonclaw 2,move amnesia","move encore 2,move calmmind");
const expected=[moves(b,0),moves(b,1)];
assert.deepEqual(expected,[["dragonclaw"],["amnesia"]]);
const pos=snapshot(b);
pos.own[0].choiceLock="dragonclaw";pos.own[1].publicEncore={move:"amnesia",duration:2};
assert.equal(b.p1.active[1].volatiles.encore.duration,2);
const checks=[];
for(const [i,h] of helpers.entries()){
  const clone=h.world(pos,"move-lock-check",null);
  const result=[moves(clone,0),moves(clone,1)];
  assert.equal(JSON.stringify(result[0])===JSON.stringify(expected[0]),i===1||i===3);
  assert.equal(JSON.stringify(result[1])===JSON.stringify(expected[1]),i===2||i===3);
  if(i===3){
    both(clone,"move dragonclaw 2,move amnesia","move protect,move calmmind");
    assert.equal(clone.p1.active[1].volatiles.encore.duration,1);
    assert.deepEqual(moves(clone,0),["dragonclaw"]);assert.deepEqual(moves(clone,1),["amnesia"]);
    both(clone,"switch 3,move amnesia","move protect,move calmmind");
    assert.ok(!clone.p1.pokemon.find(p=>p.species.id==="garchomp").volatiles.choicelock);
    assert.ok(!clone.p1.active[1].volatiles.encore);
  }
  checks.push(result);clone.destroy();
}
b.destroy();process.stdout.write(JSON.stringify({native:expected,reconstructed:checks})+"\n");

