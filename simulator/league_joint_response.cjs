const mechanics = require("./league_reply_features.cjs");

function terms(a, b, ta, tb) {
  const ha=a[4]+a[5], hb=b[4]+b[5];
  const ca=(ta-7)%5, cb=(tb-7)%5;
  const same=Number(ta>=7 && tb>=7 && ca>=3 && ca===cb);
  const split=a[7]*b[7]*(1-same);
  const either=(l,r)=>a[l]*b[r]+b[l]*a[r];
  return [same,same*ha*hb,split*ha*hb,same*(a[17]*hb+b[17]*ha),
    split*(a[17]*hb+b[17]*ha),a[13]*hb+b[13]*ha,either(13,9),a[13]*b[13],
    either(14,19),a[14]*hb+b[14]*ha,a[1]*b[1],either(13,1),either(9,7),
    a[19]*hb+b[19]*ha,a[6]*b[6],a[9]*b[9]];
}
function prob(scores) {
  const top=Math.max(...scores);
  if(!Number.isFinite(top))return scores.map(()=>0);
  const e=scores.map(s=>Math.exp(s-top));
  const z=e.reduce((a,b)=>a+b,0);
  return e.map(x=>x/z);
}
function compatible(a,b) {
  return !(a.mega && b.mega) && !(a.cmd.startsWith("switch ") && a.cmd===b.cmd);
}
function probabilities(choices, features, theta) {
  const [aa,bb]=choices;
  const first=prob(aa.map(a=>a.logit));
  const q=aa.map((a,i)=>prob(bb.map((b,j)=>{
    if(!compatible(a,b))return -Infinity;
    const v=terms(features[0][i],features[1][j],a.token,b.token);
    return b.logit+v.reduce((z,x,k)=>z+x*theta[k],0);
  })));
  const marginal=bb.map((_,j)=>first.reduce((z,p,i)=>z+p*q[i][j],0));
  return {first,q,marginal};
}
function conditioning(b,side,choices,theta,mode) {
  const features=choices.map((options,i)=>options.map(o=>mechanics.features(b,side,i,o)));
  const {q,marginal}=probabilities(choices,features,theta);
  const byLeft=new Map(choices[0].map((o,i)=>[o.cmd,i]));
  const byRight=new Map(choices[1].map((o,i)=>[o.cmd,i]));
  return (a,b)=>{
    const j=byRight.get(b.cmd);
    const p=mode==="conditional"?q[byLeft.get(a.cmd)][j]:marginal[j];
    return {...b,logit:Math.log(Math.max(p,1e-30))};
  };
}
module.exports={conditioning,probabilities};

