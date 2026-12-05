// Choose one member of a matched pair of public opposing commands.
const {distribution} = require("./league_reply_decode.cjs");
let selected=null;
let metadata=[];
function reset(){metadata=[];selected=null;}
function start(){selected=null;}
function finish(rep, group, guided){
  metadata.push({rep,group,reply:guided?selected:null});
}
function choose(b,choices,rank) {
  const options=distribution(choices);
  const classes=new Map();
  for(const item of options) {
    const key=item.cmd.replace(/\s+mega\b/g,"");
    if(!classes.has(key)) classes.set(key,{key,p:0,orders:[]});
    const entry=classes.get(key);
    entry.p+=item.p;
    entry.orders.push(item);
  }
  const ranked=Array.from(classes.values()).sort((a,c)=>c.p-a.p||(a.key<c.key?-1:a.key>c.key?1:0));
  if(!ranked.length) return false;
  const first=ranked[Math.min(rank,ranked.length-1)];
  for(const entry of [first,...ranked.filter(x=>x!==first)])
    for(const option of entry.orders)
      if(b.choose("p2",option.cmd)){
        selected={key:entry.key,mass:entry.p,cmd:option.cmd};
        b.p2.predictedReply=option.cmd;
        return true;
      }
  return false;
}
function result(){return metadata;}
module.exports={reset,start,finish,choose,result};

