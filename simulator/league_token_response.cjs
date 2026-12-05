function unary(belief,slot,token) {
  return belief.tokenUnary[slot][token];
}
function conditional(belief,a,b) {
  if(!belief.pairLeft)return b;
  const x=belief.pairLeft[a.token],y=belief.pairRight[b.token];
  let dot=0;
  for(let k=0;k<x.length;k++)dot+=x[k]*y[k];
  return {...b,logit:b.logit+Math.max(-2,Math.min(2,dot/Math.sqrt(x.length)))};
}
module.exports={unary,conditional};

