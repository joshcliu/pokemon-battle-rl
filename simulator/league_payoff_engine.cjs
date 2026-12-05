const readline = require("node:readline");
const features = require("./league_reply_features.cjs");
const replies = require("./league_payoff_replies.cjs");
const {forecast} = require(process.argv[3]);
readline.createInterface({input:process.stdin}).on("line", line => {
  try {
    const packet = JSON.parse(line);
    if (Object.hasOwn(packet, "model")) features.setModel(packet.model);
    replies.reset();
    const worlds = forecast(packet);
    process.stdout.write(JSON.stringify({worlds, options:replies.result()}) + "\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({error:error.stack}) + "\n");
  }
});

