const features=require("./league_reply_features.cjs");
function scoreVec(x,m) {
  let d=m.out.bias[0];
  for(let j=0;j<m.hidden.bias.length;j++){
    let t=m.hidden.bias[j];
    const w=m.hidden.weight[j];
    for(let k=0;k<x.length;k++)t+=w[k]*x[k];
    d+=m.out.weight[0][j]*Math.tanh(t);
  }
  return 5*x[0]+Math.max(-6,Math.min(6,d));
}
function choose(b,side,key,options,uniform,model,modal) {
  const groups=[0,1].map(i=>options(b,side,i).map(o=>({
    cmd:o.cmd,mega:o.mega,s:model?scoreVec(features.features(b,side,i,o),model):o.score*5
  })));
  const choices=[];
  for(const a of groups[0])for(const c of groups[1]){
    if(a.mega&&c.mega)continue;
    const cmd=a.cmd+","+c.cmd;
    const gumbel=modal?0:-Math.log(-Math.log(uniform(key+cmd)));
    choices.push([a.s+c.s+gumbel,cmd]);
  }
  choices.sort((a,c)=>c[0]-a[0]);
  for(const [,cmd] of choices)if(b.choose(side.id,cmd)){side.predictedReply=cmd;return true;}
  return false;
}
module.exports={scoreVec,choose};

