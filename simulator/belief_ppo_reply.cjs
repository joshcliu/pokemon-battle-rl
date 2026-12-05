// Combine the public joint prediction with the incumbent's legal joint-order mass.
const archived = require("./league_reply_decode.cjs");
function classOf(command, sheet) {
  const tokens = command.trim().toLowerCase().split(/\s+/);
  if (!sheet) return null;
  if (tokens[0] === "switch") return 0;
  if (tokens[0] !== "move") return null;
  const i = sheet[1].findIndex(([name]) => name === tokens[1]);
  if (i < 0) return null;
  let target = 0;
  if (sheet[1][i][1]) {
    const token=tokens.slice(2).find(v=>/^[-]?[12]$/.test(v));
    if (!token) return null;
    const n=Number(token);target=n>0?n:2-n;
  }
  return 1+5*i+target;
}
function choose(b,choices,key,uniform,mode,belief) {
  const pred=belief.publicPrediction;
  if (!pred || pred.sheet.some(v=>!v)) return archived.choose(b,choices,key,uniform,mode);
  const options=archived.distribution(choices);
  const mass=new Map();
  for (const o of options) {
    const cmd=o.cmd.split(",");
    const a=classOf(cmd[0],pred.sheet[0]), c=classOf(cmd[1],pred.sheet[1]);
    o.index=(a===null||c===null)?null:21*a+c;
    if (o.index!==null) mass.set(o.index,(mass.get(o.index)||0)+o.p);
  }
  for (const o of options) {
    o.rank=o.p;
    if(o.index!==null) {
      const neural=pred.mass[o.index];
      if (!Number.isFinite(neural)||neural<0) throw Error("Invalid neural reply probability");
      o.rank=o.p*Math.sqrt(Math.max(1e-10,neural)/Math.max(1e-20,mass.get(o.index)));
    }
  }
  options.sort((a,c)=>c.rank-a.rank || (a.cmd<c.cmd?-1:a.cmd>c.cmd?1:0));
  for(const o of options) if(b.choose("p2",o.cmd)){b.p2.predictedReply=o.cmd;return true;}
  return false;
}
module.exports={choose,classOf};

