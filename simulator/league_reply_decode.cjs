function masses(options) {
  const max=Math.max(...options.map(o=>o.logit));
  const raw=options.map(o=>Math.exp(o.logit-max));
  const z=raw.reduce((x,y)=>x+y,0);
  return raw.map(x=>x/z);
}
function distribution(choices) {
  const first=masses(choices[0]);
  const joint=[];
  for(const [i,x] of choices[0].entries()){
    const ys=choices[1].filter(y=>!(x.mega&&y.mega) && !(x.cmd.startsWith("switch ") && x.cmd===y.cmd));
    if(!ys.length)continue;
    const second=masses(ys);
    ys.forEach((y,j)=>joint.push({cmd:x.cmd+","+y.cmd,p:first[i]*second[j]}));
  }
  joint.sort((a,b)=>b.p-a.p || (a.cmd<b.cmd?-1:a.cmd>b.cmd?1:0));
  return joint;
}
function choose(b,choices,key,uniform,mode) {
  const joint=distribution(choices);
  if(!joint.length)return false;
  let index=0;
  if(mode==="stratified"){
    const cut=key.lastIndexOf("-"),base=key.slice(0,cut),rep=+key.slice(cut+1);
    const rank=rep<3?rep:rep-1;
    const stratum=(rank+Math.floor(6*uniform(base+"-joint-rotation")))%6;
    const q=(stratum+uniform(base+"-joint-offset"))/6;
    const total=joint.reduce((z,o)=>z+o.p,0);
    let c=0;
    index=joint.findIndex(o=>(c+=o.p)>=q*total);
    if(index<0)index=joint.length-1;
  }
  const prioritized=[joint[index],...joint.slice(0,index),...joint.slice(index+1)];
  for(const o of prioritized){
    if(b.choose("p2",o.cmd)){b.p2.predictedReply=o.cmd;return true;}
  }
  return false;
}
module.exports={distribution,choose};

