/* Browser inference for the exported original synthetic-data checkpoints. */
(function(g){
  "use strict";
  function decode(s){
    const bytes=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
    const view=new DataView(bytes.buffer); const out=new Float32Array(bytes.length/4);
    for(let i=0;i<out.length;i++) out[i]=view.getFloat32(i*4,true);
    return out;
  }
  let layers,idf;
  function getLayers(){
    if(!layers) layers=g.MODEL_DATA.cnn.layers.map(o=>({...o,w:decode(o.weights),b:decode(o.bias)}));
    return layers;
  }
  function conv(x,h,w,c,layer){
    const [kh,kw,ic,oc]=layer.shape, out=new Float32Array(h*w*oc), W=layer.w, B=layer.b;
    if(ic!==c) throw Error("Convolution input shape mismatch.");
    const cy=(kh-1)>>1,cx=(kw-1)>>1;
    for(let y=0;y<h;y++) for(let z=0;z<w;z++){
      const offset=(y*w+z)*oc;
      out.set(B,offset);
      for(let dy=0;dy<kh;dy++){
        const iy=y+dy-cy;if(iy<0||iy>=h)continue;
        for(let dx=0;dx<kw;dx++){
          const ix=z+dx-cx;if(ix<0||ix>=w)continue;
          let a=(iy*w+ix)*ic, k=(dy*kw+dx)*ic*oc;
          for(let j=0;j<ic;j++,k+=oc){
            const val=x[a+j]; if(val===0)continue;
            for(let o=0;o<oc;o++)out[offset+o]+=val*W[k+o];
          }
        }
      }
      for(let o=0;o<oc;o++) if(out[offset+o]<0)out[offset+o]=0;
    }
    return out;
  }
  function pool(x,h,w,c){
    const oh=h>>1,ow=w>>1,o=new Float32Array(oh*ow*c);
    for(let y=0;y<oh;y++)for(let z=0;z<ow;z++){
      const a=((y*2)*w+z*2)*c,b=a+c,d=a+w*c,e=d+c,off=(y*ow+z)*c;
      for(let k=0;k<c;k++)o[off+k]=Math.max(x[a+k],x[b+k],x[d+k],x[e+k]);
    }
    return o;
  }
  function dense(x,layer,relu){
    const n=layer.shape[1],out=Float32Array.from(layer.b);
    for(let i=0;i<x.length;i++)for(let j=0;j<n;j++)out[j]+=x[i]*layer.w[i*n+j];
    if(relu)for(let j=0;j<n;j++)out[j]=Math.max(0,out[j]);
    return out;
  }
  function softmax(logits){
    const max=Math.max(...logits),p=Array.from(logits,x=>Math.exp(x-max)),total=p.reduce((a,b)=>a+b,0);
    return p.map(x=>x/total);
  }
  function forward(input){
    if(input.length!==4096)throw Error("Expected 64 × 64 grayscale input.");
    const l=getLayers(),a=conv(input,64,64,1,l[0]);
    const b=conv(pool(a,64,64,16),32,32,16,l[1]);
    const feature=conv(pool(b,32,32,32),16,16,32,l[2]);
    const channels=64,spatial=256,maxes=new Float32Array(channels);
    for(let pix=0;pix<spatial;pix++)for(let k=0;k<channels;k++)maxes[k]=Math.max(maxes[k],feature[pix*channels+k]);
    const hidden=dense(maxes,l[3],true),scores=softmax(dense(hidden,l[4],false));
    return {l,feature,hidden,scores};
  }
  function groupScore(scores,isStroke){return isStroke?scores[1]+scores[2]:scores[0];}
  function occlusion(input,heat,isStroke,before){
    if(!heat.some(v=>v>0))return null;
    // Choose the contiguous 4 × 4 Grad-CAM window with greatest summed attribution.
    let best=-1,px=0,py=0;
    for(let y=0;y<=12;y++)for(let x=0;x<=12;x++){
      let sum=0;for(let dy=0;dy<4;dy++)for(let dx=0;dx<4;dx++)sum+=heat[(y+dy)*16+x+dx];
      if(sum>best){best=sum;px=x*4;py=y*4;}
    }
    const side=16;let border=0,n=0,inside=0;
    for(let y=Math.max(0,py-1);y<=Math.min(63,py+side);y++)for(let x=Math.max(0,px-1);x<=Math.min(63,px+side);x++){
      if(x>=px&&x<px+side&&y>=py&&y<py+side){inside+=input[y*64+x];continue;}
      border+=input[y*64+x];n++;
    }
    const fill=border/n,masked=Float32Array.from(input);
    for(let y=py;y<py+side;y++)for(let x=px;x<px+side;x++)masked[y*64+x]=fill;
    const after=groupScore(forward(masked).scores,isStroke);
    const location=(py+side/2<32?"upper":"lower")+" "+(px+side/2<32?"left":"right");
    return {x:px,y:py,size:side,location,before,after,drop:before-after,patchMean:inside/(side*side)*255,ringMean:fill*255};
  }
  function cnn(input){
    const {l,feature,hidden,scores}=forward(input);
    const normal=scores[0],stroke=scores[1]+scores[2],isStroke=stroke>=normal,target=groupScore(scores,isStroke);
    const channels=64,spatial=256;
    // Grad-CAM targets the winning GROUP score (normal vs sum of two stroke classes).
    // d(group score)/d(logit_j) = p_j * (membership_j - group score).
    const gradLogits=scores.map((p,j)=>p*(((isStroke?j!==0:j===0)?1:0)-target));
    const gradHidden=new Float64Array(hidden.length);
    for(let i=0;i<hidden.length;i++)if(hidden[i]>0)for(let j=0;j<scores.length;j++)gradHidden[i]+=l[4].w[i*scores.length+j]*gradLogits[j];
    const gradPool=new Float64Array(channels);
    for(let k=0;k<channels;k++)for(let i=0;i<hidden.length;i++)gradPool[k]+=l[3].w[k*hidden.length+i]*gradHidden[i];
    const heat=new Float32Array(spatial);let highest=0;
    for(let pix=0;pix<spatial;pix++){
      let v=0;for(let k=0;k<channels;k++)v+=feature[pix*channels+k]*gradPool[k]/spatial;
      heat[pix]=Math.max(v,0);highest=Math.max(highest,heat[pix]);
    }
    if(highest>0)for(let i=0;i<spatial;i++)heat[i]/=highest;
    const xai={normal,stroke,isStroke,target,uncertain:target<.65,region:occlusion(input,heat,isStroke,target)};
    return {scores,heat,classes:g.MODEL_DATA.cnn.classes,xai};
  }
  function tokenize(text){
    return text.normalize("NFKD").replace(/\p{M}/gu,"").toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu)||[];
  }
  function scoreForest(data,features){
    const scores=new Float64Array(data.classes.length);
    for(const t of data.trees){
      let i=0;
      while(t[i].length===4){const node=t[i];i=features[node[2]]<=node[3]?node[0]:node[1];}
      for(let j=0;j<scores.length;j++)scores[j]+=t[i][j]/data.trees.length;
    }
    return Array.from(scores);
  }
  function rf(text){
    const data=g.MODEL_DATA.rf,counts=new Map(),terms=new Map(),tokens=tokenize(text);
    if(!idf)idf=decode(data.idf);
    const add=word=>{if(Object.prototype.hasOwnProperty.call(data.vocab,word)){
      const i=data.vocab[word];counts.set(i,(counts.get(i)||0)+1);terms.set(i,word);
    }};
    for(let i=0;i<tokens.length;i++){add(tokens[i]);if(i+1<tokens.length)add(tokens[i]+" "+tokens[i+1]);}
    if(!counts.size)throw Error("This practice note has no words in the model vocabulary. Try an example.");
    const features=new Float32Array(idf.length);let square=0;
    for(const [i,n] of counts){features[i]=n*idf[i];square+=features[i]**2;}
    const norm=Math.sqrt(square);for(const [i] of counts)features[i]/=norm;
    const scores=scoreForest(data,features),target=scores.indexOf(Math.max(...scores));
    const effects=[];
    // Remove each represented feature, L2-normalize the remainder, and rerun
    // the actual Random Forest. Measure the SAME selected class's score.
    if(counts.size>1)for(const [i] of counts){
      const altered=Float32Array.from(features);altered[i]=0;
      let sq=0;for(const j of counts.keys())sq+=altered[j]**2;
      if(sq<=0)continue;
      const n=Math.sqrt(sq);for(const j of counts.keys())altered[j]/=n;
      const after=scoreForest(data,altered)[target];
      effects.push({term:terms.get(i),before:scores[target],after,drop:scores[target]-after});
    }
    effects.sort((a,b)=>b.drop-a.drop||a.term.localeCompare(b.term));
    return {classes:data.classes,scores,tokens:tokens.length,features:counts.size,
            xai:{target:data.classes[target],before:scores[target],tested:effects.length,important:effects.filter(e=>e.drop>=.005).slice(0,3)}};
  }
  g.MultidiseaseModels={cnn,rf,decode};
})(globalThis);
