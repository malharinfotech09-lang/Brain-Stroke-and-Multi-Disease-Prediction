const assert=require("node:assert/strict"); const f=require("./fixtures.json");
const fs=require("node:fs"),path=require("node:path"); const base="../../docs";
require(base+"/model-data.js"); require(base+"/models.js");
const m=globalThis.MultidiseaseModels;
let maxCnn=0,maxRf=0;
for(const [name,x] of Object.entries(f.cnn)){
  const result=m.cnn(m.decode(x.input));
  const diff=Math.max(...result.scores.map((p,i)=>Math.abs(p-x.expected[i])));
  maxCnn=Math.max(maxCnn,diff); assert.ok(diff<0.001,name+" CNN parity difference "+diff);
  assert.equal(result.heat.length,256);assert.ok(result.heat.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
  const e=result.xai,expected=x.xai;
  assert.ok(expected,name+" missing independent Python XAI fixture");
  assert.equal(e.isStroke,expected.is_stroke);
  assert.equal(e.uncertain,expected.uncertain);
  for(const key of ["normal","stroke","target"])assert.ok(Math.abs(e[key]-expected[key])<.001,key+" XAI parity");
  if(expected.region){
    assert.ok(e.region);
    for(const key of ["x","y","size","location"])assert.equal(e.region[key],expected.region[key],name+" patch "+key);
    for(const key of ["before","after","drop"])assert.ok(Math.abs(e.region[key]-expected.region[key])<.001,key+" occlusion parity");
  }else assert.equal(e.region,null);
  console.log(name,result.scores.map(p=>(100*p).toFixed(2)).join(" / "), "occlusion score drop",e.region?(100*e.region.drop).toFixed(2)+" pp":"not available");
}
for(const x of f.rf){
  const result=m.rf(x.input),diff=Math.max(...result.scores.map((p,i)=>Math.abs(p-x.expected[i])));
  maxRf=Math.max(maxRf,diff);assert.ok(diff<0.001,"RF parity difference "+diff);
  assert.equal(result.xai.target,x.xai.target);
  assert.equal(result.xai.tested,x.xai.tested);
  assert.equal(result.xai.important.length,x.xai.important.length);
  for(let i=0;i<x.xai.important.length;i++){
    const actual=result.xai.important[i],expected=x.xai.important[i];
    assert.equal(actual.term,expected.term);
    for(const key of ["before","after","drop"])assert.ok(Math.abs(actual[key]-expected[key])<.001,"RF explanation "+key);
  }
}
assert.throws(()=>m.rf("zxqprmv"),/no words/);
console.log("Model and XAI parity PASS; max CNN difference",maxCnn,"max RF difference",maxRf);
