const readline = require("node:readline");
const {forecast} = require(process.argv[3]);
readline.createInterface({input:process.stdin}).on("line", line=>{
  try {
    const p=JSON.parse(line);
    p.coverage={offered:0,used:0};
    const worlds=forecast(p);
    process.stdout.write(JSON.stringify({worlds,coverage:p.coverage})+"\n");
  } catch(e) { process.stdout.write(JSON.stringify({error:e.stack})+"\n"); }
});

