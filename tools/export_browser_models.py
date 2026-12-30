"""Export the trusted original Multidisease demo checkpoints for browser inference."""
from pathlib import Path
import os, sys, json, base64, csv
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"docs"
ORIGINAL=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT
sys.path.insert(0,str(ORIGINAL))
from ml.predict import cnn, forest, predict_text_explain
from ml.generate_dataset import CLASSES
from ml.image_processing import model_input, decode_image
from ml.predict import explain_model_input
import tensorflow as tf
def f32(a): return base64.b64encode(np.asarray(a,dtype="<f4").tobytes()).decode()
c=cnn()
layers=[]
for layer in c.layers:
    weights=layer.get_weights()
    if weights:
        layers.append({"name":layer.name,"shape":list(weights[0].shape),"weights":f32(weights[0]),"bias":f32(weights[1])})
p=forest(); v=p.named_steps["tfidf"]; rf=p.named_steps["forest"]
trees=[]
for e in rf.estimators_:
    t=e.tree_
    nodes=[]
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            val=t.value[i,0]
            nodes.append([float(x) for x in val/val.sum()])
        else:
            nodes.append([int(t.children_left[i]),int(t.children_right[i]),int(t.feature[i]),float(t.threshold[i])])
    trees.append(nodes)
# Leaves have 5 values; internal nodes have 4. This model has five classes.
data={"cnn":{"layers":layers,"classes":[x.replace("_"," ").title() for x in CLASSES]},
      "rf":{"trees":trees,"vocab":v.vocabulary_,"idf":f32(v.idf_),"classes":[str(x).title() for x in rf.classes_]}}
(DEST/"model-data.js").write_text("globalThis.MODEL_DATA = "+json.dumps(data,separators=(",",":"))+";\n",encoding="utf-8")
sample_rows={}
with (ORIGINAL/"dataset/disease_text.csv").open(newline="",encoding="utf-8") as f:
    for row in csv.DictReader(f):
        sample_rows.setdefault(row["disease"],row["text"])
samples={}
for cls in CLASSES:
    path=ORIGINAL/"dataset/images"/cls/"000.png"
    (DEST/"assets"/(cls+".png")).write_bytes(path.read_bytes())
    rgb=decode_image(path.read_bytes())
    inputs=model_input(rgb)
    scores, _, xai=explain_model_input(inputs,c)
    samples[cls]={"input":f32(inputs),"expected":scores.tolist(),"xai":xai}
fixtures={"cnn":samples,"rf":[{"input":s,"expected":p.predict_proba([s])[0].tolist(),"xai":predict_text_explain(s)[2]} for s in sample_rows.values()]}
(ROOT/"tests/frontend/fixtures.json").write_text(json.dumps(fixtures,separators=(",",":")),encoding="utf-8")
(DEST/"samples.js").write_text("globalThis.TEXT_SAMPLES = "+json.dumps(sample_rows)+";\n",encoding="utf-8")
print("Exported models:", len(trees), "trees;",len(layers),"CNN layers")
