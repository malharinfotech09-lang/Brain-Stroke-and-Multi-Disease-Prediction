const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const root="../../docs";
const elements=new Map();const element=id=>{if(!elements.has(id))elements.set(id,{addEventListener(){},setAttribute(){},classList:{contains(){return false;},toggle(){}},dataset:{}});return elements.get(id);};
const context=vm.createContext({
  document:{getElementById(id){return element(id)},querySelectorAll(){return []}},
  matchMedia(){return {matches:true}},setTimeout,Uint8Array,Uint8ClampedArray,Float32Array,Math,console
});
vm.runInContext(fs.readFileSync(path.join(__dirname,root,"app.js"),"utf8"),context);
vm.runInContext(`
  const pixels = rgba();
  for(let i=0;i<size*size;i++){const a=i*4;pixels[a]=255;pixels[a+3]=255;}
  const g=grayscale(pixels);
  if(g.gray[0]!==76 || g.out[1]!==76)throw Error("Bad grayscale");
  const b=denoise(g.gray);if(b[0]!==76||b[b.length-1]!==76)throw Error("Bad blur");
  const binary=binaryImage(b,75);if(binary.count!==65536||binary.out[2]!==255)throw Error("Bad binary threshold");
  const binary2=binaryImage(b,76);if(binary2.count!==0)throw Error("Binary should use strictly greater than");
  const input=input64(b);if(input.length!==4096||Math.abs(input[0]-76/255)>1e-6)throw Error("Bad normalized model input");
  const mask=thresholdOverlay(pixels,binary.out);if(mask[1]===0)throw Error("No threshold overlay");
  const heatmask=heatOverlay(pixels,new Float32Array(256).fill(1));if(heatmask.length!==pixels.length)throw Error("Bad attribution overlay");
  switchModule("multi");if(!$("brain-panel").hidden||$("multi-panel").hidden)throw Error("Multi compartment");
  switchModule("brain");if($("brain-panel").hidden||!$("multi-panel").hidden)throw Error("Brain compartment");
  if(strokeDecision({isStroke:true,uncertain:false,target:.9}).answer!=="YES")throw Error("Yes verdict");
  if(strokeDecision({isStroke:false,uncertain:true,target:.54}).answer!=="NO"||strokeDecision({isStroke:false,uncertain:true,target:.54}).state!=="uncertain")throw Error("Uncertain no leaning");
  if(strokeDecision(null).answer!=="—")throw Error("No model verdict");
  console.log("Processing and compartment tests PASS");
`,context);
