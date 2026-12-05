// Features of a legal response in one world sampled from the public team sheet.
const clamp = (x, low, high) => Math.max(low, Math.min(x, high));
const hp = p => p && !p.fainted ? p.hp / Math.max(p.maxhp, 1) : 0;
const active = p => !!p && !p.fainted;
const boost = (p, k) => p ? (p.boosts[k] || 0) / 6 : 0;
const protect = new Set(["protect","detect","spikyshield","kingsshield","burningbulwark","silktrap","banefulbunker","obstruct"]);
const redirect = new Set(["followme","ragepowder","allyswitch"]);
const speed = new Set(["tailwind","trickroom","icywind","electroweb","thunderwave","bulldoze","scaryface","stringshot"]);
const status = new Set(["spore","sleeppowder","willowisp","thunderwave","hypnosis","yawn","poisonpowder","toxic"]);

function token(belief, slot, o) {
  const words=o.cmd.split(" ");
  if (words[0]==="pass") return 0;
  if (words[0]==="switch") return o.switchSlot;
  const mi=belief.moves[slot].indexOf(words[1]);
  if (mi<0) return null;
  const target=/^-?[12]$/.test(words.at(-1)) ? Number(words.at(-1)) : 0;
  return 7+5*mi+target+2+(o.mega?20:0);
}

function features(b,side,slot,o) {
  const [kind,id,...args]=o.cmd.split(" ");
  const move=kind==="move"?b.dex.moves.get(id):null;
  const target=/^-?[12]$/.test(args.at(-1)||"")?Number(args.at(-1)):0;
  const p=side.active[slot], partner=side.active[1-slot];
  const enemies=side.foe.active;
  const first=target>0?enemies[target-1]:null;
  const other=target>0?enemies[2-target]:null;
  const sw=kind==="switch"?side.pokemon.find(q=>q.name===o.cmd.slice(7)):null;
  const otherHp=enemies.map(hp);
  const weather=b.field.weather||"";
  const trick=!!b.field.pseudoWeather.trickroom;
  let eff=0,stab=0,race=0;
  if (move && active(first) && active(p)) {
    eff=b.dex.getImmunity(move.type,first)?clamp(b.dex.getEffectiveness(move.type,first),-3,3)/3:-1;
    stab=Number(p.hasType(move.type));
    const faster=p.getStat("spe")>=first.getStat("spe");
    race=Number(trick?!faster:faster);
  }
  const physical=move?.category==="Physical", special=move?.category==="Special";
  const s=Number;
  return [
    clamp(o.score,-3,3),s(kind==="switch"),s(kind==="pass"),s(!!o.mega),
    s(physical),s(special),s(move?.category==="Status"),s(target>0),s(target<0),
    s(move?.target==="allAdjacent"||move?.target==="allAdjacentFoes"),(move?.basePower||0)/160,
    (move?.priority||0)/5,move&&typeof move.accuracy==="number"?move.accuracy/100:1,
    s(protect.has(id)),s(redirect.has(id)),s(speed.has(id)),s(status.has(id)),s(id==="fakeout"),
    s(!!move?.heal),s(!!move?.boosts),s(!!move?.selfSwitch),s(!!move?.recoil),s(!!move?.flags?.contact),
    hp(p),hp(partner),hp(first),hp(other),hp(sw),Math.min(...otherHp),Math.max(...otherHp),
    s(!!p?.status),s(!!partner?.status),s(!!first?.status),s(!!p?.volatiles?.stall),
    s(p?.activeMoveActions===0),boost(p,"atk"),boost(p,"spa"),boost(first,"def"),boost(first,"spd"),
    eff,stab,race,s(trick),s(!!side.sideConditions.tailwind),s(!!side.foe.sideConditions.tailwind),
    s(weather==="raindance"||weather==="primordialsea"),s(weather==="sunnyday"||weather==="desolateland"),
    s(b.field.terrain==="psychicterrain"),Math.min(b.turn,20)/20,
    side.pokemon.filter(active).length/4,side.foe.pokemon.filter(active).length/4
  ];
}

function hidden(vec,layer) {
  return layer.bias.map((bias,j)=>{
    let z=bias;
    const w=layer.weight[j];
    for(let k=0;k<vec.length;k++) z+=w[k]*vec[k];
    return Math.tanh(z);
  });
}

let model=null;
function setModel(value){model=value;}
function adjusted(b,side,slot,o,action,belief) {
  const old=belief.logits[slot][action];
  if (!model) return old;
  const h=hidden(features(b,side,slot,o),model.hidden);
  let delta=model.output.bias[0];
  for(let k=0;k<h.length;k++) delta+=h[k]*model.output.weight[0][k];
  return model.temperature*old+clamp(delta,-8,8);
}
module.exports={token,features,adjusted,setModel};
