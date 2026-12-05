// Store the incumbent's joint public classes per modeled world, or apply a neural residual.
const archived=require("./league_reply_decode.cjs");
const {classOf}=require("./belief_ppo_reply.cjs");
let records=[];
function reset(){records=[];}
function result(){return records;}
function choose(b,choices,key,uniform,mode,belief){
  const payload=belief.replyResidual;
  if (!payload) return archived.choose(b,choices,key,uniform,mode);
  const dist=archived.distribution(choices);
  const original=new Map();
  let total=0;
  for(const item of dist){
    const cmd=item.cmd.split(",");
    const l=classOf(cmd[0],payload.sheet[0]),r=classOf(cmd[1],payload.sheet[1]);
    const idx=(l===null||r===null)?441:21*l+r;
    original.set(idx,(original.get(idx)||0)+item.p);
    total+=item.p;
    const correction=(idx<441 && payload.shift)?payload.shift[idx]:0;
    if(!Number.isFinite(correction))throw Error("Invalid residual");
    item.adjusted=item.p*Math.exp(correction);
  }
  if(payload.audit && total>0) records.push(Array.from(original,([i,p])=>[i,p/total]));
  if(payload.shift)dist.sort((a,c)=>c.adjusted-a.adjusted||(a.cmd<c.cmd?-1:a.cmd>c.cmd?1:0));
  for(const o of dist) if(b.choose("p2",o.cmd)){b.p2.predictedReply=o.cmd;return true;}
  return false;
}
module.exports={choose,reset,result};

