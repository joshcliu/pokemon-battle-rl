// Table-solving opponent (scripts/table_solver_mb.py). A verbatim copy of the frozen
// public_reply_search.cjs, which stays untouched, plus one new operation, "table". The
// existing operations are unchanged; the check stage asserts that "values" matches the
// frozen file output for output.
// Versioned from the frozen first-round simulator. New hidden-world samples and
// reply distributions are built strictly from the learner's open-sheet view.
const readline = require("node:readline");
const crypto = require("node:crypto");
const {Battle, Dex} = require(process.argv[2] + "/dist/sim");
const id = s => String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
function words(key) {
  const bytes = crypto.createHash("sha256").update(key).digest();
  return [0, 2, 4, 6].map(i => bytes.readUInt16LE(i));
}
function uniform(key) { return (words(key)[0]+.5)/65536; }

function setFor(mon, key) {
  if (!mon) return {species:"Magikarp", ability:"No Ability", moves:["Splash"], level:50};
  const species = Dex.species.get(mon.species);
  // Use model-specific estimates for opposing private spreads. The learner provides its own stats.
  const physical = mon.moves.reduce((n,m) => {
    const move = Dex.moves.get(m);
    return n + (move.category === "Physical" ? 1 : -1 * (move.category === "Special")) * move.basePower;
  }, 0) > 0;
  const fast = species.baseStats.spe >= 80 && uniform(key) < .75;
  const evs = {hp:fast?2:32, atk:0, def:0, spa:0, spd:fast?0:2, spe:fast?32:0};
  evs[physical?"atk":"spa"] = 32;
  const nature = fast ? (physical?"Jolly":"Timid") : (physical?"Adamant":"Modest");
  return {name:mon.name || species.name, species:species.isMega ? species.baseSpecies : species.name, ability:mon.ability,
          item:mon.item, moves:mon.moves, evs, nature, level:50};
}

function patchMon(b, p, visible) {
  if (!visible) {
    p.hp=0; p.fainted=true; p.faintQueued=false;
    return;
  }
  const species=b.dex.species.get(visible.species);
  if (species.isMega && p.species.id!==species.id) {
    p.formeChange(species, null, true);
    for(const q of p.side.pokemon) q.canMegaEvo=null;
  }
  if (visible.stats && visible.stats.hp) {
    p.maxhp=visible.stats.hp; p.baseMaxhp=p.maxhp;
    for(const k of ["atk","def","spa","spd","spe"]) if (visible.stats[k]) {
      p.storedStats[k]=visible.stats[k]; p.baseStoredStats[k]=visible.stats[k];
    }
  }
  p.hp=Math.max(1,Math.round(visible.hp*p.maxhp));
  p.status=visible.status;
  p.statusState=b.initEffectState({id:p.status,target:p,time:2,startTime:2,stage:1});
  p.boosts={...p.boosts,...visible.boosts};
  p.item=id(visible.item); if (visible.ability) p.ability=id(visible.ability);
  p.activeTurns=visible.first?1:3; p.activeMoveActions=visible.first?0:2;
  if (visible.last) p.lastMove=b.dex.getActiveMove(visible.last);
  for(const slot of p.moveSlots) {
    const i=visible.moves.indexOf(slot.id);
    if(i>=0) slot.pp=Math.max(0,Math.min(slot.maxpp,visible.pp[i]));
  }
  if(visible.protect>0) {
    p.volatiles.stall=b.initEffectState({id:"stall",target:p,duration:2,
                                        counter:Math.min(729,3 ** (visible.protect+1))});
  }
}

function world(pos,key,belief) {
  const b=new Battle({formatid:"gen9championsvgc2026regmb",seed:words(key+"init")});
  const boards=[pos.own.slice(),pos.foe.slice()];
  if(pos.bench){
    boards[0].push(...pos.bench[0]);boards[1].push(...pos.bench[1]);
    const guesses=belief ? pos.unknown.filter(x=>belief.bench.includes(x.name)) :
      pos.unknown.slice().sort((x,y)=>uniform(key+x.species)-uniform(key+y.species));
    if(belief && guesses.length!==pos.vacancies) throw Error("Invalid sampled bench");
    boards[1].push(...guesses.slice(0,pos.vacancies));
  }
  boards.forEach((mons,j) => b.setPlayer("p"+(j+1),
    {name:j===0?"Us":"Them",team:mons.map((m,i)=>{
      const set=setFor(m,key+j+"-"+i);
      const spread=j===1 && m && belief && belief.spreads[m.name];
      if(spread) Object.assign(set,spread);
      return set;
    })}));
  boards.forEach((mons,j)=>{
    if(!b.choose("p"+(j+1),"team "+mons.map((_,i)=>i+1).join("")))
      throw Error("Invalid hypothetical lead/bench order");
  });
  b.turn=pos.turn;
  boards.forEach((mons,j) => {
    const side=b.sides[j];
    mons.forEach((m,i)=>{
      const p=side.pokemon[i];
      patchMon(b,p,m);
      if(j===1 && m && belief){
        p.modelRosterSlot=belief.roster.indexOf(m.name)+1;
        if(p.modelRosterSlot<1)throw Error("Missing world roster name "+m.name);
      }
    });
    side.pokemonLeft=mons.filter(Boolean).length;
    side.sideConditions={};
    for(const [name,amount] of Object.entries(pos.sides[j])) {
      const cond=id(name);
      if(!["tailwind","reflect","lightscreen","auroraveil","safeguard","mist"].includes(cond)) continue;
      const duration=(cond==="tailwind"?4:5)-Math.max(0,pos.turn-amount);
      side.sideConditions[cond]=b.initEffectState({id:cond,target:side,duration:Math.max(1,duration)});
    }
  });
  const weather=Object.entries(pos.weather)[0];
  b.field.weather=weather?id(weather[0]):"";
  b.field.weatherState=b.initEffectState({id:b.field.weather,duration:weather?Math.max(1,5-pos.turn+weather[1]):0});
  b.field.terrain=""; b.field.terrainState=b.initEffectState({id:""}); b.field.pseudoWeather={};
  for(const [name,start] of Object.entries(pos.field)){
    const effect=id(name); const state=b.initEffectState({id:effect,duration:Math.max(1,5-pos.turn+start)});
    if(effect.endsWith("terrain")){b.field.terrain=effect;b.field.terrainState=state;}
    else if(["trickroom","magicroom","wonderroom","gravity"].includes(effect)) b.field.pseudoWeather[effect]=state;
  }
  b.makeRequest("move");
  return b;
}

function pressure(b,p,t,move) {
  if(!t || t.fainted) return 0;
  if(!move.basePower || !b.dex.getImmunity(move.type,t)) return 0;
  const physical=move.category==="Physical";
  // This ranks hypothetical replies outside the Showdown move event. Include
  // current boosts here. The real forecasted turn applies move-specific abilities.
  const attack = p.getStat(physical ? "atk" : "spa", false, true);
  const defense = t.getStat(physical ? "def" : "spd", false, true);
  const ratio = attack / Math.max(1, defense);
  const mult=2**b.dex.getEffectiveness(move.type,t) * (p.hasType(move.type)?1.5:1);
  const frac=(.44*move.basePower*ratio+2)*mult/t.maxhp;
  const hp=t.hp/t.maxhp;
  return Math.min(hp,frac)+.35*(frac>=hp)+.07*Math.max(0,move.priority);
}
function options(b,side,i){
  const p=side.active[i];
  if(!p || p.fainted) return [{cmd:"pass",score:0}];
  const req=side.activeRequest.active[i];
  const result=[];
  for(const slot of req.moves){
    if(slot.disabled || slot.pp===0) continue;
    const m=b.dex.moves.get(slot.id), tgt=slot.target||m.target;
    let targets=[0];
    if(["normal","any","adjacentFoe"].includes(tgt))
      targets=side.foe.active.flatMap((q,j)=>q&&!q.fainted?[j+1]:[]);
    if(tgt==="adjacentAlly" || tgt==="adjacentAllyOrSelf")
      targets=side.active.flatMap((q,j)=>q&&!q.fainted&&(j!==i||tgt==="adjacentAllyOrSelf")?[-j-1]:[]);
    for(const t of targets) {
      let score=0;
      if(t>0) score=pressure(b,p,side.foe.active[t-1],m);
      else if(t===0) score=side.foe.active.reduce((v,q)=>v+.75*pressure(b,p,q,m),0);
      if(["protect","detect","spikyshield"].includes(m.id)) score=p.volatiles.stall?-.3:.23;
      if(m.id==="fakeout") score+=p.activeMoveActions===0?.65:-1;
      if(!m.basePower && ["spore","sleeppowder","willowisp","thunderwave"].includes(m.id) && t>0 && !side.foe.active[t-1].status) score+=.43;
      if(m.heal) score+=.45*(1-p.hp/p.maxhp);
      if(m.boosts && m.target==="self") score+=.25*p.hp/p.maxhp;
      result.push({cmd:"move "+m.id+(t?" "+t:""),score});
      if(req.canMegaEvo) result.push({cmd:"move "+m.id+" mega"+(t?" "+t:""),score:score+.22,mega:true});
    }
  }
  if(!req.trapped){
    for(const reserve of side.pokemon.slice(2)) if(reserve.hp && !reserve.fainted){
      const threats=side.foe.active.filter(q=>q&&!q.fainted);
      const safer=threats.reduce((total,foe)=>{
        const attackOn=target=>Math.max(0,...foe.moveSlots.map(m=>pressure(b,foe,target,b.dex.moves.get(m.id))));
        return total+attackOn(p)-attackOn(reserve);
      },0);
      result.push({cmd:"switch "+reserve.name,score:-.35+.45*safer,switchSlot:reserve.modelRosterSlot});
    }
  }
  return result;
}
function chooseModeledMove(b,side,key,temperature) {
  const [a,c]=[options(b,side,0),options(b,side,1)];
  const choices=[];
  for(const x of a) for(const y of c) if(!(x.mega&&y.mega)){
    const cmd=x.cmd+","+y.cmd;
    const noise=-Math.log(-Math.log(uniform(key+cmd)));
    choices.push([x.score+y.score+temperature*noise,cmd]);
  }
  choices.sort((x,y)=>y[0]-x[0]);
  for(const [,cmd] of choices) if(b.choose(side.id,cmd)){side.predictedReply=cmd;return true;}
  return false;
}

// Convert each legal Showdown option back to the same slot and move order
// that the hypothetical BC observer used to emit the corresponding logits.
function learnedReply(b, belief, key) {
  const side=b.p2;
  const choices=[];
  for(let i=0;i<2;i++){
    const opts=options(b,side,i);
    const mapped=opts.map(o=>{
      const words=o.cmd.split(" ");
      let token;
      if(words[0]==="pass") token=0;
      else if(words[0]==="switch") {
        token=o.switchSlot;
        if(!token) throw Error("Missing source slot for "+o.cmd);
      } else {
        const mi=belief.moves[i].indexOf(words[1]);
        if(mi<0) return null;
        const target=/^-?[12]$/.test(words.at(-1))?Number(words.at(-1)):0;
        token=7+5*mi+target+2+(o.mega?20:0);
      }
      const logit=belief.logits[i][token];
      if(!Number.isFinite(logit)) throw Error("Invalid modeled reply logit");
      return {...o, token, logit};
    }).filter(Boolean);
    if(!mapped.length)return false;
    choices.push(mapped);
  }
  // The released actor samples a first command, then renormalizes the second
  // after excluding joint conflicts. Sample with deterministic public-world RNG.
  const ordered=(xs,salt)=>xs.map(x=>[x.logit-Math.log(-Math.log(uniform(salt+x.cmd))),x])
    .sort((a,b)=>b[0]-a[0]).map(x=>x[1]);
  for(const x of ordered(choices[0],key+"-0")){
    const ys=choices[1].filter(y=>!(x.mega&&y.mega) &&
      !(x.cmd.startsWith("switch ")&&x.cmd===y.cmd));
    for(const y of ordered(ys,key+"-1")){
      const cmd=x.cmd+","+y.cmd;
      if(b.choose("p2",cmd)){side.predictedReply=cmd;return true;}
    }
  }
  return false;
}

function nextMove(b,key) {
  for (let phase=0; phase<12; phase++) {
    if (b.ended) return true;
    const state=b.requestState;
    const pending=b.sides.filter(side=>!side.isChoiceDone());
    if (!pending.length || !["move","switch"].includes(state)) return false;
    for (const side of pending) {
      if (state==="switch") {
        if (!b.choose(side.id,"default")) return false;
      } else if (!chooseModeledMove(b,side,key+"-"+phase+side.id,side === b.p1 ? 0.10 : 0.20)) {
        if (!b.choose(side.id,"default")) return false;
      }
    }
    if (state==="move") return true;
  }
  return false;
}
function snapshot(b) {
  function describe(p){return !p||p.fainted||!p.hp?null:{
    hp:p.hp/p.maxhp,status:p.status,boosts:p.boosts,baseSpeed:p.species.baseStats.spe,
    species:p.species.id,ability:p.ability,moves:p.moveSlots.map(x=>x.id)};}
  return {own:b.p1.active.map(describe),foe:b.p2.active.map(describe),
          bench:b.sides.map(s=>s.pokemon.filter(p=>!s.active.includes(p)).map(describe).filter(Boolean)),
          unknown:[],vacancies:0,
          field:b.field.pseudoWeather.trickroom?{trickroom:1}:{},
          sides:b.sides.map(s=>Object.fromEntries(Object.keys(s.sideConditions).map(k=>[k,1])))};
}
function forecastReplies(input){
  return input.beliefs.flatMap((belief,i)=>{
    const key=input.key+"-"+i;
    const modeled=world(input.position,key,belief);
    const heuristic=world(input.position,key,belief);
    const success=learnedReply(modeled,belief,key)&&chooseModeledMove(heuristic,heuristic.p2,key,.2);
    const pair=success?[[modeled.p2.predictedReply,heuristic.p2.predictedReply]]:[];
    modeled.destroy();heuristic.destroy();
    return pair;
  });
}
// ---------------------------------------------------------------- table operation
// Here p1 is the searcher (the table bot) and p2 is the side it models (the planner).
// belief.models holds one [2][107] logit array per generic player type, computed from the
// imagined observation of p2; belief.logits is BC's (models[0]).
function mappedChoices(b, belief, logits) {
  const side=b.p2, choices=[];
  for(let i=0;i<2;i++){
    const mapped=options(b,side,i).map(o=>{
      const words=o.cmd.split(" ");
      let token;
      if(words[0]==="pass") token=0;
      else if(words[0]==="switch") {
        token=o.switchSlot;
        if(!token) throw Error("Missing source slot for "+o.cmd);
      } else {
        const mi=belief.moves[i].indexOf(words[1]);
        if(mi<0) return null;
        const target=/^-?[12]$/.test(words.at(-1))?Number(words.at(-1)):0;
        token=7+5*mi+target+2+(o.mega?20:0);
      }
      const logit=logits[i][token];
      if(!Number.isFinite(logit)) throw Error("Invalid modeled reply logit");
      return {...o, token, logit};
    }).filter(Boolean);
    if(!mapped.length) return null;
    choices.push(mapped);
  }
  return choices;
}
function probe(b, cmd) {
  // b is a scratch world: p1 has not chosen, so a legal p2 choice never runs the turn.
  b.p2.choice.cantUndo=false;
  return b.choose("p2", cmd);
}
function jointRanking(b, choices) {
  const norm=xs=>{const m=Math.max(...xs.map(x=>x.logit));
    const z=Math.log(xs.reduce((s,x)=>s+Math.exp(x.logit-m),0))+m;
    return xs.map(x=>({...x, lp:x.logit-z}));};
  const [a,c]=choices.map(norm);
  const pairs=[];
  for(const x of a) for(const y of c){
    if(x.mega&&y.mega) continue;
    if(x.cmd.startsWith("switch ")&&x.cmd===y.cmd) continue;
    pairs.push({cmd:x.cmd+","+y.cmd, lp:x.lp+y.lp});
  }
  return pairs.sort((p,q)=>q.lp-p.lp);
}
function candidateColumns(b, belief, limit) {
  // Tier 0: each player type's greedy joint order and the heuristic reply.
  // Tier 1: BC's most likely legal joint orders, with probabilities.
  const tops=[], ranked=[];
  belief.models.forEach(logits=>{
    const ch=mappedChoices(b,belief,logits);
    if(!ch) return;
    for(const p of jointRanking(b,ch)) if(probe(b,p.cmd)){tops.push(p.cmd);break;}
  });
  b.p2.choice.cantUndo=false;
  if(chooseModeledMove(b,b.p2,"heuristic",0)) tops.push(b.p2.predictedReply);
  const bc=mappedChoices(b,belief,belief.logits);
  if(bc) for(const p of jointRanking(b,bc)){
    if(ranked.length>=limit) break;
    if(probe(b,p.cmd)) ranked.push({cmd:p.cmd, p:Math.exp(p.lp)});
  }
  return {tops, ranked};
}
function table(input){
  const rows=input.orders, ncols=input.columns ?? 8, samples=input.beliefs.length;
  if(![2,4,8].includes(samples)) throw Error("Invalid world sample count");
  const serials=[], keys=[], score=new Map();
  const entry=cmd=>{if(!score.has(cmd))score.set(cmd,{cmd,top:0,p:0});return score.get(cmd);};
  for(let rep=0;rep<samples;rep++){
    const key=input.key+"-"+rep, belief=input.beliefs[rep];
    const b=world(input.position,key,belief);
    serials.push(JSON.stringify(b.toJSON())); keys.push(key);
    const {tops, ranked}=candidateColumns(b,belief,2*ncols);
    for(const cmd of new Set(tops)) entry(cmd).top+=1;
    for(const r of ranked) entry(r.cmd).p+=r.p/samples;
    b.destroy();
  }
  const columns=[...score.values()].sort((x,y)=>(y.top-x.top)||(y.p-x.p)).slice(0,ncols).map(x=>x.cmd);
  // depth 1: one leaf per cell. depth 3: a trace of three leaves, continued with the same
  // heuristic play for both sides that the planner's forecast uses (nextMove).
  const depth=input.depth ?? 1;
  if(![1,3].includes(depth)) throw Error("Unsupported table depth");
  const leaves=serials.map((serial,w)=>rows.map(order=>columns.map(col=>{
    const c=Battle.fromJSON(serial);
    c.resetRNG(words(keys[w]+"turn"));
    let leaf=null;
    if(c.choose("p2",col) && c.choose("p1",order)){
      const valueInput=()=>c.ended ? (c.winner==="Us"?1:c.winner==="Them"?0:.5) : snapshot(c);
      const trace=[valueInput()];
      for(let step=1;step<depth;step++){
        if(!nextMove(c,keys[w]+"-continuation-"+step)) break;
        trace.push(valueInput());
      }
      if(trace.length===depth) leaf=depth===1 ? trace[0] : trace;
    }
    c.destroy();
    return leaf;
  })));
  return {columns, leaves};
}
function forecast(input){
  if(input.operation==="table")return table(input);
  if(input.operation==="replies")return forecastReplies(input);
  const depth=input.depth ?? 1;
  if (![1,3].includes(depth)) throw Error("Unsupported public rollout depth");
  const samples=input.samples ?? 4;
  if (![4,8,12].includes(samples) || input.beliefs?.length!==samples) throw Error("Invalid world sample count");
  const worlds=[];
  for(let rep=0;rep<samples;rep++){
    const key=input.key+"-"+rep;
    const belief=input.beliefs[rep];
    const b=world(input.position,key,belief);
    const learned=rep%4!==3 && learnedReply(b,belief,key);
    if(!learned && !chooseModeledMove(b,b.p2,key,.20)){b.destroy();continue;}
    const serial=JSON.stringify(b.toJSON());
    const leaves=[];
    for(const order of input.orders){
      const c=Battle.fromJSON(serial);
      for (const side of c.sides) for (const mon of side.pokemon) {
        if (mon.lastMove && !mon.lastMove.flags) throw Error("Invalid cloned last move for " + mon.name);
      }
      c.resetRNG(words(key+"turn"));
      if(!c.choose("p1",order)){
        c.destroy();
        if(input.partial){leaves.push(null);continue;}
        break;
      }
      const valueInput=()=>c.ended ? (c.winner==="Us"?1:c.winner==="Them"?0:.5) : snapshot(c);
      const trace=[valueInput()];
      for (let step=1;step<depth;step++) {
        if (!nextMove(c,key+"-continuation-"+step)) break;
        trace.push(valueInput());
      }
      c.destroy();
      if (trace.length!==depth) break;
      leaves.push(depth===1 ? trace[0] : trace);
    }
    b.destroy();
    if(leaves.length===input.orders.length)worlds.push(leaves);
  }
  return worlds;
}
const input=readline.createInterface({input:process.stdin});
input.on("line",line=>{
  try{process.stdout.write(JSON.stringify({worlds:forecast(JSON.parse(line))})+"\n");}
  catch(e){process.stdout.write(JSON.stringify({error:e.stack})+"\n");}
});
