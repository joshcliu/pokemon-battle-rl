// Exercise the deployed public-world builder and native Last Respects callback.
const assert = require("node:assert/strict");
const { Dex } = require(process.argv[2] + "/dist/sim");
const helpers = process.argv.slice(3).map(p => require(p));
const move = Dex.moves.get("lastrespects");
function mon(name, ability, moves) {
  return {name, species:name, ability, item:"", moves, pp:moves.map(() => 10),
    hp:1, status:"", boosts:{}, first:false, last:"", protect:0, baseSpeed:70};
}
const fish=mon("Basculegion","adaptability",["lastrespects","aquajet"]);
const wing=mon("Pelipper","keeneye",["watergun","protect"]);
const fox=mon("Sylveon","pixilate",["hypervoice","protect"]);
const cat=mon("Incineroar","blaze",["flamethrower","protect"]);
const urs=mon("Ursaring","guts",["slash","protect"]);
const bee=mon("Beedrill","swarm",["poisonjab","protect"]);
const rat=mon("Raticate","guts",["bite","protect"]);
const dog=mon("Granbull","intimidate",["crunch","protect"]);
for (const missing of [0,1,2]) {
  const p={own:[fish,wing],foe:[fox,cat],bench:[[urs,bee].slice(missing),[rat,dog].slice(missing)],
    vacancies:0,unknown:[],turn:2,weather:{},field:{},sides:[{},{}]};
  for (let i=0;i<helpers.length;i++) {
    const b=helpers[i].world(p,"native-fallen-check",null);
    try {
      const value=(i===1 || i===3)?missing:0;
      for (const side of b.sides) {
        assert.equal(side.pokemonLeft,4-missing);
        assert.equal(side.totalFainted,value);
        assert.equal(move.basePowerCallback.call(b,side.active[0]),50+50*value);
      }
    } finally { b.destroy(); }
  }
  if (missing===0) {
    const packet={position:p,key:"native-fallen-parity",orders:["move lastrespects 1,move watergun 1","move aquajet 2,move protect"],
      depth:1,samples:4,beliefs:Array.from({length:4},()=>({
        bench:[],spreads:{},roster:[fox.name,cat.name,rat.name,dog.name],
        moves:[fox.moves,cat.moves],logits:[Array(107).fill(0),Array(107).fill(0)]
      }))};
    // Equal public states and equal move priorities must produce the same one-turn results.
    const reference=helpers[0].forecast(packet);
    assert.ok(reference.length>0);
    for (const h of helpers.slice(1)) assert.deepEqual(h.forecast(packet),reference);
  }
}
console.log("Validated both sides at zero, one and two KOs, and zero-KO forecast parity.");

