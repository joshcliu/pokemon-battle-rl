// Training-only forked rollouts from real simulator states. Never loaded by a benchmark submission.
const readline=require("node:readline");
const {Battle,Teams,TeamValidator}=require(process.argv[2]+"/dist/sim");
const {words,chooseModeledMove}=require(process.argv[3]);

function hydrate(log){
  const reset=log[0], teams=reset.teams.map(t=>Teams.import(t));
  const valid=new TeamValidator(reset.format);
  for(const t of teams){const err=valid.validateTeam(t); if(err?.length)throw Error(err.join(" "));}
  const b=new Battle({formatid:reset.format,seed:reset.seed});
  b.setPlayer("p1",{name:"Learner",team:teams[0]});b.setPlayer("p2",{name:"Opponent",team:teams[1]});
  if(reset.openTeamSheets && !b.ruleTable.has("forceopenteamsheets"))b.showOpenTeamSheets();
  for(const step of log.slice(1)){
    if(step.op!=="step")throw Error("Unexpected training history operation");
    for(const [side,order] of Object.entries(step.choices))b.choose(side,order);
  }
  return b;
}
function playTurn(b,key){
  const state=b.requestState;
  if(state!=="move" && state!=="switch")return false;
  const pending=b.sides.filter(s=>!s.isChoiceDone());
  if(!pending.length)return false;
  for(const s of pending){
    if(state==="switch"){
      if(!b.choose(s.id,"default"))return false;
    }else if(!chooseModeledMove(b,s,key+s.id,.18) && !b.choose(s.id,"default"))return false;
  }
  return true;
}
function sideHp(s){
  const mons=s.pokemon.filter(m=>m && !m.fainted && m.hp>0);
  return [mons.length,mons.reduce((n,m)=>n+m.hp/m.maxhp,0)];
}
function margin(b,seat){
  const a=sideHp(b.getSide(seat)),c=sideHp(b.getSide(seat==="p1"?"p2":"p1"));
  return (a[0]-c[0]+a[1]-c[1])/8;
}
function evaluate(q){
  const b=hydrate(q.log),seat=q.seat,foe=seat==="p1"?"p2":"p1";
  try{
    if(b.ended || b.turn!==q.turn || b.getSide(seat).isChoiceDone())throw Error("Training prefix mismatch");
    const roster=b.getSide(seat).active.map(m=>!m||m.fainted||!m.hp?null:m.name);
    if(JSON.stringify(roster)!==JSON.stringify(q.active))throw Error("Active Pokémon mismatch: "+JSON.stringify([roster,q.active]));
    const saved=JSON.stringify(b.toJSON()),out=[];
    for(const [rep,response] of q.replies.entries()){
      const reply=b.getSide(foe).isChoiceDone()?null:response;
      const draw=[];
      for(const order of q.orders){
        const c=Battle.fromJSON(saved);
        try{
          const key=q.key+"-"+rep;
          c.resetRNG(words(key));
          if(reply && !c.choose(foe,reply)){draw.push(null);continue;}
          if(!c.choose(seat,order)){draw.push(null);continue;}
          const one=margin(c,seat);
          let three=one;
          for(let k=0;k<50 && !c.ended;k++){
            if(!playTurn(c,key+"-"+k))break;
            if(c.turn<=q.turn+3)three=margin(c,seat);
          }
          const win=c.ended?(c.winner===c.getSide(seat).name?1:c.winner?-1:0):null;
          draw.push([win,one,three]);
        }finally{c.destroy();}
      }
      out.push(draw);
    }
    return out;
  }finally{b.destroy();}
}
readline.createInterface({input:process.stdin}).on("line",line=>{
  try{process.stdout.write(JSON.stringify({returns:evaluate(JSON.parse(line))})+"\n");}
  catch(e){process.stdout.write(JSON.stringify({error:e.stack})+"\n");}
});

