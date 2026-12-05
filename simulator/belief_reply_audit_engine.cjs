const readline=require("node:readline");
const model=require("./league_reply_features.cjs");
const decoder=require("./belief_reply_residual.cjs");
const {forecast}=require(process.argv[3]);
readline.createInterface({input:process.stdin}).on("line",line=>{
  try{
    const packet=JSON.parse(line);
    if(Object.hasOwn(packet,"model")) model.setModel(packet.model);
    decoder.reset();
    const worlds=forecast(packet);
    process.stdout.write(JSON.stringify({worlds,options:decoder.result()})+"\n");
  }catch(e){process.stdout.write(JSON.stringify({error:e.stack})+"\n");}
});

