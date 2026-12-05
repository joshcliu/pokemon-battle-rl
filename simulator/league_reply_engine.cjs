// The helper is derived from the archived, corrected forecasting implementation.
const readline=require("node:readline");
const {world,options,forecast}=require(process.argv[3]);
const features=require("./league_reply_features.cjs");

function inspect(packet) {
  return packet.beliefs.map((belief,i)=>{
    const b=world(packet.position,packet.key+"-"+i,belief);
    try {
      return [0,1].map(slot=>{
        const result=[];
        for(const o of options(b,b.p2,slot)) {
          const token=features.token(belief,slot,o);
          if(token===null)continue;
          if(!(token>=0&&token<47))throw Error("Unsupported M-B reply token "+token);
          result.push([token,belief.logits[slot][token],features.features(b,b.p2,slot,o)]);
        }
        return result;
      });
    } finally {b.destroy();}
  });
}

readline.createInterface({input:process.stdin}).on("line",line=>{
  try {
    const packet=JSON.parse(line);
    if(Object.hasOwn(packet,"model"))features.setModel(packet.model);
    const result={worlds:forecast(packet)};
    if(packet.collect)result.options=inspect(packet);
    process.stdout.write(JSON.stringify(result)+"\n");
  } catch(error) {process.stdout.write(JSON.stringify({error:error.stack})+"\n");}
});
