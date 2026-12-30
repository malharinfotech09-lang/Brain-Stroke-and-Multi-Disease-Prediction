"use strict";
const $=id=>document.getElementById(id);
const size=256;
const stages=Array.from(document.querySelectorAll(".stage"));
const reduceMotion=matchMedia("(prefers-reduced-motion: reduce)").matches;
const delay=ms=>new Promise(r=>setTimeout(r,reduceMotion?0:ms));
let sample="hemorrhagic_stroke",upload=null,working=false,hasResults=false,last=null,activeModule="brain",textWorking=false;
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x));
const showError=(el,t)=>{el.hidden=!t;el.textContent=t||"";};
const rgba=()=>new Uint8ClampedArray(size*size*4);
function canvasImage(id,arr){
  $(id).getContext("2d").putImageData(new ImageData(arr,size,size),0,0);
}
function grayscale(original){
  const gray=new Uint8Array(size*size),out=rgba();
  for(let i=0;i<gray.length;i++){const q=4*i;const v=Math.round(.299*original[q]+.587*original[q+1]+.114*original[q+2]);gray[i]=v;out[q]=out[q+1]=out[q+2]=v;out[q+3]=255;}
  return {gray,out};
}
function reflected(i,n){return i<0?-i:i>=n?2*n-2-i:i;}
function denoise(gray){
  const out=new Uint8Array(gray.length);
  const kernel=[1,2,1];
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    let total=0;for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){total+=kernel[dy+1]*kernel[dx+1]*gray[reflected(y+dy,size)*size+reflected(x+dx,size)];}
    out[y*size+x]=Math.round(total/16);
  }
  return out;
}
function binaryImage(blur,threshold){
  const out=rgba();let count=0;
  for(let i=0;i<blur.length;i++){const q=i*4,v=blur[i]>threshold?255:0;if(v)count++;out[q]=out[q+1]=out[q+2]=v;out[q+3]=255;}
  return {out,count};
}
function input64(blur){
  const out=new Float32Array(64*64);
  for(let y=0;y<64;y++)for(let x=0;x<64;x++){
    let total=0;for(let dy=0;dy<4;dy++)for(let dx=0;dx<4;dx++)total+=blur[(y*4+dy)*size+x*4+dx];
    // Python OpenCV resize uses rounded 8-bit values before normalization.
    out[y*64+x]=Math.round(total/16)/255;
  }
  return out;
}
function thresholdOverlay(original,binary){
  const out=new Uint8ClampedArray(original);
  for(let i=0;i<binary.length;i+=4)if(binary[i]){out[i]=.55*original[i]+.45*255;out[i+1]=.55*original[i+1]+.45*85;out[i+2]=.55*original[i+2]+.45*48;}
  return out;
}
function heatOverlay(original,heat){
  // Bilinear upsampling of the original last-convolution Grad-CAM map.
  const out=new Uint8ClampedArray(original);
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const fx=clamp((x+.5)*16/size-.5,0,15),fy=clamp((y+.5)*16/size-.5,0,15);
    const x0=Math.floor(fx),y0=Math.floor(fy),x1=Math.min(x0+1,15),y1=Math.min(y0+1,15),dx=fx-x0,dy=fy-y0;
    const h=(1-dy)*((1-dx)*heat[y0*16+x0]+dx*heat[y0*16+x1])+dy*((1-dx)*heat[y1*16+x0]+dx*heat[y1*16+x1]);
    const q=(y*size+x)*4,a=.8*h;
    out[q]=original[q]*(1-a)+255*a;out[q+1]=original[q+1]*(1-a)+110*(1-h)*a;out[q+2]=original[q+2]*(1-a);
  }
  return out;
}
function loadImage(url){
  return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error("Unable to open this PNG or JPEG."));img.src=url;});
}
async function originalImage(){
  const url=upload?URL.createObjectURL(upload):"assets/"+sample+".png";
  try{
    const img=await loadImage(url);
    if(img.naturalWidth*img.naturalHeight>20_000_000)throw Error("Image is too large (maximum 20 megapixels).");
    const canvas=document.createElement("canvas");canvas.width=canvas.height=size;
    const ctx=canvas.getContext("2d",{willReadFrequently:true});ctx.fillStyle="#000";ctx.fillRect(0,0,size,size);
    const scale=Math.min(size/img.naturalWidth,size/img.naturalHeight),w=Math.max(1,Math.round(img.naturalWidth*scale)),h=Math.max(1,Math.round(img.naturalHeight*scale));
    ctx.drawImage(img,Math.floor((size-w)/2),Math.floor((size-h)/2),w,h);
    return ctx.getImageData(0,0,size,size).data;
  }finally{if(upload)URL.revokeObjectURL(url);}
}
function stageStatus(index,state){
  const el=stages[index];el.classList.remove("active","complete");
  if(state!=="idle")el.classList.add(state);
  el.querySelector(".step-status").textContent=state==="complete"?"Complete":state==="active"?"Processing":"Waiting";
}
function setProgress(n){
  $("progress-fill").style.width=(n*25)+"%";document.querySelector(".progress-track").setAttribute("aria-valuenow",n);
}
async function animateStage(i,action,message){
  stageStatus(i,"active");$("pipeline-status").textContent=message;
  await delay(260);action();stageStatus(i,"complete");setProgress(i+1);await delay(130);
}
function updateBars(el,classes,scores){
  el.replaceChildren();const rows=classes.map((name,i)=>({name,score:scores[i]})).sort((a,b)=>b.score-a.score);
  for(const r of rows){
    const block=document.createElement("div"),label=document.createElement("div");label.className="bar-label";
    const name=document.createElement("span"),value=document.createElement("strong");name.textContent=r.name;value.textContent=(r.score*100).toFixed(2)+"%";label.append(name,value);
    const track=document.createElement("div");track.className="bar-track";const bar=document.createElement("div");bar.className="bar-fill";track.append(bar);track.setAttribute("role","meter");track.setAttribute("aria-label",r.name);track.setAttribute("aria-valuemin","0");track.setAttribute("aria-valuemax","100");track.setAttribute("aria-valuenow",(r.score*100).toFixed(2));
    block.append(label,track);el.append(block);requestAnimationFrame(()=>requestAnimationFrame(()=>bar.style.width=(r.score*100)+"%"));
  }
  return rows[0];
}
function switchModule(module,scroll=false){
  activeModule=module==="multi"?"multi":"brain";
  for(const name of ["brain","multi"]){
    const selected=name===activeModule,tab=$(name+"-tab");
    $(name+"-panel").hidden=!selected;tab.classList.toggle("active",selected);tab.setAttribute("aria-selected",String(selected));tab.tabIndex=selected?0:-1;
  }
  if(scroll)$("workbench").scrollIntoView({behavior:reduceMotion?"auto":"smooth"});
}
function strokeDecision(x){
  if(!x)return {state:"idle",answer:"—",certainty:"Not assessed",summary:"Enable the synthetic CNN to see its model prediction; preprocessing alone does not classify."};
  const lean=x.isStroke?"YES":"NO",group=x.isStroke?"stroke-like":"normal-like";
  return {state:x.uncertain?"uncertain":x.isStroke?"positive":"negative",answer:lean,
    certainty:x.uncertain?"UNCERTAIN · model leaning":"Demo model leaning",
    summary:"The CNN leans "+group+" ("+(x.target*100).toFixed(2)+"% group score). "+(x.uncertain?"Below the illustrative 65% cutoff; this is an uncertain result.":"Above the illustrative 65% cutoff.")+" This synthetic-data result cannot diagnose or rule out real stroke."};
}
function drawDecision(x){
  const d=strokeDecision(x);$("stroke-decision").dataset.state=d.state;$("stroke-answer").textContent=d.answer;$("stroke-certainty").textContent=d.certainty;$("stroke-summary").textContent=d.summary;
}
function renderTextExplanation(result){
  const x=result.xai;const fmt=v=>(100*v).toFixed(2)+"%";const el=$("text-xai-features");el.replaceChildren();
  $("text-xai-summary").textContent="The model selected "+x.target+" at "+fmt(x.before)+" using "+result.features+" recognized features. "+(x.important.length?"These features lowered that category's score when removed independently.":"No single tested feature lowered the selected category's score by at least 0.5 percentage points, so a specific supporting phrase was not established.")+" "+x.tested+" feature-removal tests performed.";
  for(const e of x.important){
    const item=document.createElement("article");item.className="term-row";
    const term=document.createElement("strong");term.textContent="“"+e.term+"”";
    const values=document.createElement("span");values.textContent=fmt(e.before)+" → "+fmt(e.after);
    const drop=document.createElement("span");drop.className="term-drop";drop.textContent="−"+(100*e.drop).toFixed(2)+" pp";
    item.append(term,values,drop);el.append(item);
  }
}
function showXai(pred){
  const x=pred.xai,fmt=v=>(100*v).toFixed(2)+"%",group=x.isStroke?"stroke-like":"normal";
  drawDecision(x);
  $("xai-result").hidden=false;
  $("xai-verdict").textContent=x.uncertain?"Uncertain — leans "+group+" pattern":(x.isStroke?"Stroke-like pattern":"Normal-like pattern");
  $("xai-badge").textContent=x.uncertain?"Low score separation":"Demo model decision";
  $("xai-badge").classList.toggle("uncertain",x.uncertain);
  $("xai-stroke").textContent=fmt(x.stroke);$("xai-normal").textContent=fmt(x.normal);
  $("xai-reason").textContent="The CNN assigns "+fmt(x.stroke)+" of its class score to the two stroke categories combined and "+fmt(x.normal)+" to normal. "+(x.uncertain?"Neither group reaches the illustrative 65% cutoff, so the demo reports uncertainty.":"The "+group+" group has the higher score and passes the illustrative 65% cutoff.");
  $("xai-evidence").hidden=!x.region;$("xai-noheat").hidden=!!x.region;
  if(x.region){
    const r=x.region;
    $("xai-region").textContent="Grad-CAM highlights model attention. The dashed patch in the "+r.location+" part of the displayed image contains the strongest contiguous positive attribution; coordinates are image-relative, not anatomical.";
    $("xai-intensity").textContent="Patch mean intensity: "+r.patchMean.toFixed(1)+"/255 · neighboring ring: "+r.ringMean.toFixed(1)+"/255. These are pixel statistics, not diagnostic findings.";
    $("xai-before").textContent=fmt(r.before);$("xai-after").textContent=fmt(r.after);
    const change=Math.abs(r.drop*100).toFixed(2)+" percentage points";
    $("xai-occlusion").textContent=r.drop>.01?"Replacing that patch with the neighboring grayscale average lowered the "+group+" group score by "+change+". This supports the patch's relevance to this model.":r.drop<-.01?"Replacing the highlighted patch increased the "+group+" group score by "+change+". This perturbation does not support a simple causal explanation.":"The group score changed by only "+change+". This perturbation offers weak evidence that the patch influences the decision.";
    const ctx=$("overlay").getContext("2d");ctx.save();ctx.strokeStyle="#eafcff";ctx.lineWidth=1.8;ctx.setLineDash([5,4]);ctx.strokeRect(r.x*4+1,r.y*4+1,r.size*4-2,r.size*4-2);ctx.restore();
  }
}
function changeBinary(){
  const threshold=Number($("threshold").value);$("threshold-value").textContent=threshold;$("binary-caption").textContent="Blur + threshold "+threshold;
  if(!last||working)return;
  const binary=binaryImage(last.blur,threshold);canvasImage("binary",binary.out);
  if(!last.pred)canvasImage("overlay",thresholdOverlay(last.original,binary.out));
  if(!last.pred)$("overlay-note").textContent="Orange pixels are selected by the threshold ("+(binary.count/(size*size)*100).toFixed(1)+"% of the displayed image); this is not an identified infection or stroke.";
}
function selectSample(key){
  if(working)return;sample=key;upload=null;$("scan-upload").value="";$("file-title").textContent="Drop an image here";$("file-subtitle").textContent="or click to browse files";$("allow-cnn").checked=true;
  document.querySelectorAll(".sample").forEach(b=>{b.classList.toggle("active",b.dataset.sample===key);b.setAttribute("aria-pressed",b.dataset.sample===key);});showError($("image-error"),"");
}
async function setUpload(file){
  if(!file||working)return;
  if(!/\.(png|jpe?g)$/i.test(file.name)||!["","image/png","image/jpeg"].includes(file.type)){showError($("image-error"),"Please select a PNG or JPEG image.");return;}
  if(file.size>8*1024*1024||file.size===0){showError($("image-error"),"Choose a non-empty image no larger than 8 MB.");return;}
  const signature=new Uint8Array(await file.slice(0,8).arrayBuffer());
  if(!((signature[0]===137&&signature[1]===80&&signature[2]===78&&signature[3]===71)||(signature[0]===255&&signature[1]===216&&signature[2]===255))){
    showError($("image-error"),"The file does not appear to be a valid PNG or JPEG.");return;
  }
  upload=file;sample=null;$("allow-cnn").checked=true;$("file-title").textContent=file.name;$("file-subtitle").textContent=(file.size/1024).toFixed(1)+" KB · processed locally";
  document.querySelectorAll(".sample").forEach(b=>{b.classList.remove("active");b.setAttribute("aria-pressed","false");});showError($("image-error"),"");
}
function busy(state){
  working=state;
  for(const el of [$("analyze-image"),$("demo-top"),$("demo-hero"),$("scan-upload"),$("threshold"),$("allow-cnn"),...document.querySelectorAll(".sample")])el.disabled=state;
  $("analyze-image").textContent=state?"Processing…":"Process image";
  $("download-output").disabled=state||!hasResults;
}
async function analyzeImage(){
  if(working)return;
  showError($("image-error"),"");hasResults=false;last=null;busy(true);$("stroke-decision").dataset.state="idle";$("stroke-answer").textContent="…";$("stroke-certainty").textContent="Processing";$("stroke-summary").textContent="Preparing the practice image and running the synthetic model if enabled.";$("cnn-result").hidden=true;$("xai-result").hidden=true;stages.forEach((_,i)=>stageStatus(i,"idle"));setProgress(0);
  try{
    const original=await originalImage();const {gray,out}=grayscale(original);const blur=denoise(gray);const threshold=Number($("threshold").value);const binary=binaryImage(blur,threshold);
    await animateStage(0,()=>canvasImage("original",original),"Resizing and preparing input…");
    await animateStage(1,()=>canvasImage("gray",out),"Converting RGB to grayscale…");
    await animateStage(2,()=>{canvasImage("binary",binary.out);$("binary-caption").textContent="Blur + threshold "+threshold;},"Applying Gaussian blur and threshold…");
    let pred=null;
    stageStatus(3,"active");$("pipeline-status").textContent=$("allow-cnn").checked?"Running CNN, Grad-CAM and occlusion test…":"Overlaying threshold-selected pixels…";
    await delay(210);
    if($("allow-cnn").checked)pred=MultidiseaseModels.cnn(input64(blur));
    if(pred){
      canvasImage("overlay",heatOverlay(original,pred.heat));$("overlay-caption").textContent="Grad-CAM + test patch";
      $("overlay-note").textContent="Warm colors indicate positive attribution to the winning normal/stroke group. The dashed box is used for the occlusion test; it is not a medically verified lesion.";
      showXai(pred);$("cnn-result").hidden=false;const top=updateBars($("cnn-bars"),pred.classes,pred.scores);$("cnn-top").textContent=top.name;$("cnn-score").textContent=(top.score*100).toFixed(2)+"% model score";
    }else{
      drawDecision(null);canvasImage("overlay",thresholdOverlay(original,binary.out));$("overlay-caption").textContent="Threshold mask overlay";
      $("overlay-note").textContent="Orange pixels are selected by the threshold ("+(binary.count/(size*size)*100).toFixed(1)+"% of the displayed image); this is not an identified infection or stroke.";
    }
    stageStatus(3,"complete");setProgress(4);last={original,blur,pred};hasResults=true;$("pipeline-status").textContent="Complete · all four stages rendered.";
  }catch(error){drawDecision(null);showError($("image-error"),error.message||"Unable to process image.");$("pipeline-status").textContent="Processing stopped. Check your image.";stages.forEach(s=>s.classList.remove("active"));}
  finally{busy(false);}
}
function chooseText(key){
  $("text-sample").value=key;if(key)$("note").value=TEXT_SAMPLES[key];$("char-count").textContent=$("note").value.length+" / 3000";
}
async function analyzeText(){
  if(textWorking)return;
  showError($("text-error"),"");const text=$("note").value.trim();
  if(!text){showError($("text-error"),"Enter a practice note or choose a fictional example.");return;}
  if(text.length>3000){showError($("text-error"),"The practice note must be 3,000 characters or fewer.");return;}
  textWorking=true;$("analyze-text").disabled=true;$("analyze-text").textContent="Classifying…";
  try{
    await delay(260);const result=MultidiseaseModels.rf(text);
    $("text-empty").hidden=true;$("text-result").hidden=false;
    const top=updateBars($("text-bars"),result.classes,result.scores);
    $("text-top").textContent=top.name;$("text-score").textContent=(top.score*100).toFixed(2)+"% model score"; $("text-features").textContent=result.tokens+" tokens · "+result.features+" vocabulary features";renderTextExplanation(result);
  }catch(e){$("text-result").hidden=true;$("text-empty").hidden=false;showError($("text-error"),e.message);}
  finally{textWorking=false;$("analyze-text").disabled=false;$("analyze-text").textContent="Classify text";}
}
async function runDemo(module=activeModule){
  switchModule(module,true);
  if(module==="multi"){
    if(textWorking)return;chooseText("diabetes");await analyzeText();
  }else{
    if(working)return;selectSample("hemorrhagic_stroke");$("threshold").value="127";changeBinary();await analyzeImage();
  }
}
function saveOutputs(){
  if(!hasResults)return;
  const c=document.createElement("canvas");c.width=1100;c.height=342;
  const ctx=c.getContext("2d");ctx.fillStyle="#091521";ctx.fillRect(0,0,c.width,c.height);ctx.fillStyle="#e8f5f9";ctx.font="bold 19px system-ui";ctx.fillText("Multidisease Lab — illustrative processing output",12,24);
  ctx.font="12px system-ui";ctx.fillStyle="#a2b6c4";ctx.fillText("Educational only; not a medical diagnosis. Dashed box = occlusion test patch, not a lesion.",12,42);
  ["original","gray","binary","overlay"].forEach((id,i)=>{const x=12+i*273;ctx.drawImage($(id),x,54,256,256);ctx.fillStyle="#edf6fb";ctx.font="bold 14px system-ui";ctx.fillText(["Original","Grayscale","Binary","Region visualization"][i],x,330);});
  c.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="multidisease-demo-output.png";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);},"image/png");
}
document.querySelectorAll(".sample").forEach(b=>{b.setAttribute("aria-pressed",String(b.classList.contains("active")));b.addEventListener("click",()=>selectSample(b.dataset.sample));});
$("scan-upload").addEventListener("change",e=>setUpload(e.target.files[0]));
const drop=$("drop-zone");["dragenter","dragover"].forEach(event=>drop.addEventListener(event,e=>{e.preventDefault();if(!working)drop.classList.add("drag");}));["dragleave","drop"].forEach(event=>drop.addEventListener(event,e=>{e.preventDefault();drop.classList.remove("drag");}));drop.addEventListener("drop",e=>setUpload(e.dataTransfer.files[0]));
$("threshold").addEventListener("input",changeBinary);
$("analyze-image").addEventListener("click",analyzeImage);$("analyze-text").addEventListener("click",analyzeText);$("demo-top").addEventListener("click",()=>runDemo(activeModule));$("demo-hero").addEventListener("click",()=>runDemo("brain"));$("demo-multi").addEventListener("click",()=>runDemo("multi"));
$("text-sample").addEventListener("change",e=>chooseText(e.target.value));$("note").addEventListener("input",()=>{$("text-sample").value="";$("char-count").textContent=$("note").value.length+" / 3000";});
$("text-upload").addEventListener("change",async e=>{const file=e.target.files[0];if(!file)return;if(file.size>12000||!/\.txt$/i.test(file.name)){showError($("text-error"),"Choose a plain text file up to 12 KB.");return;}try{const raw=await file.arrayBuffer();const text=new TextDecoder("utf-8",{fatal:true}).decode(raw);if(text.length>3000)throw Error("The file exceeds 3,000 characters.");$("note").value=text;$("char-count").textContent=text.length+" / 3000";$("text-sample").value="";showError($("text-error"),"");}catch(e){showError($("text-error"),e.message);}});
$("download-output").addEventListener("click",saveOutputs);

document.querySelectorAll("[data-module]").forEach(tab=>{tab.addEventListener("click",()=>switchModule(tab.dataset.module));tab.addEventListener("keydown",e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();const next=activeModule==="brain"?"multi":"brain";switchModule(next);$(next+"-tab").focus();}});});
document.querySelectorAll("[data-open-module]").forEach(link=>link.addEventListener("click",e=>{e.preventDefault();switchModule(link.dataset.openModule,true);}));
