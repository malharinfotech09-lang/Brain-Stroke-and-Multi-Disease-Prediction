"""Model inference for local demonstrations; do not load untrusted model files."""
from functools import lru_cache
from pathlib import Path
import os
import json
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("MULTIDISEASE_MODELS", ROOT/"models"))

def metadata(kind):
    path = MODELS/f"{kind}_metrics.json"
    if not path.is_file(): return {}
    return json.loads(path.read_text(encoding="utf-8"))

@lru_cache(maxsize=1)
def cnn():
    import tensorflow as tf
    return tf.keras.models.load_model(MODELS/"stroke_cnn.keras", compile=False)

@lru_cache(maxsize=1)
def forest():
    import joblib
    return joblib.load(MODELS/"disease_rf.joblib")

def result_scores(classes, scores):
    return [{"name": str(label).replace("_", " ").title(), "score": round(float(score)*100, 2)}
            for label, score in sorted(zip(classes, scores), key=lambda v: v[1], reverse=True)]

def group_score(scores, is_stroke):
    return float(scores[1] + scores[2] if is_stroke else scores[0])

def occlusion_evidence(model, input_array, heat, is_stroke, before):
    """Replace the highest-attribution contiguous patch with its border mean."""
    if not np.any(heat > 0):
        return None
    # Heatmap is 16×16; each cell covers 4×4 normalized input pixels.
    best, px, py = -1., 0, 0
    for y in range(13):
        for x in range(13):
            value = float(heat[y:y+4, x:x+4].sum())
            if value > best:
                best, px, py = value, x*4, y*4
    side = 16
    img = input_array.reshape(64, 64)
    patch = img[py:py+side, px:px+side]
    y0, y1 = max(0, py-1), min(64, py+side+1)
    x0, x1 = max(0, px-1), min(64, px+side+1)
    region = img[y0:y1, x0:x1]
    ring = np.ones(region.shape, dtype=bool)
    ring[py-y0:py-y0+side, px-x0:px-x0+side] = False
    fill = float(region[ring].mean())
    masked = img.copy()
    masked[py:py+side, px:px+side] = fill
    after = group_score(model(masked[None,...,None], training=False).numpy()[0], is_stroke)
    location = ("upper" if py+side/2<32 else "lower") + " " + ("left" if px+side/2<32 else "right")
    return {"x": px, "y": py, "size": side, "location": location, "before": before, "after": after,
            "drop": before-after, "patch_mean": float(patch.mean()*255), "ring_mean": fill*255}

def explain_model_input(input_array, model=None):
    """Return original CNN scores, group-targeted Grad-CAM, and computed XAI evidence."""
    import tensorflow as tf
    model = cnn() if model is None else model
    input_array = np.asarray(input_array, dtype=np.float32).reshape(64,64,1)
    x = tf.convert_to_tensor(input_array[None,...])
    grad_model = tf.keras.Model(model.inputs, [model.get_layer("last_conv").output, model.outputs[0]])
    with tf.GradientTape() as tape:
        activations, scores = grad_model(x, training=False)
        normal_t = scores[0,0]
        stroke_t = tf.reduce_sum(scores[0,1:])
        # Select the higher group's score, not the highest individual class.
        selected = tf.where(stroke_t >= normal_t, stroke_t, normal_t)
    grads = tape.gradient(selected, activations)
    weights = tf.reduce_mean(grads, axis=(1,2))
    heat = tf.reduce_sum(activations[0] * weights[0], axis=-1)
    heat = tf.maximum(heat, 0)
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()
    values = scores.numpy()[0]
    normal, stroke = float(values[0]), float(values[1]+values[2])
    is_stroke = stroke >= normal
    target = group_score(values, is_stroke)
    evidence = {"normal": normal, "stroke": stroke, "is_stroke": is_stroke, "target": target,
                "uncertain": target < .65,
                "region": occlusion_evidence(model, input_array, heat, is_stroke, target)}
    return values, heat, evidence

def predict_image_explain(rgb):
    from ml.image_processing import model_input
    from ml.generate_dataset import CLASSES
    if not (MODELS/"stroke_cnn.keras").is_file() or not metadata("image"):
        raise FileNotFoundError("CNN model not available. Run the training command in README.md.")
    values, heat, evidence = explain_model_input(model_input(rgb))
    return result_scores(CLASSES, values), heat, metadata("image").get("training_source","unknown"), evidence

def predict_image(rgb):
    """Backward-compatible interface for scripts using the three output fields."""
    scores, heat, source, _ = predict_image_explain(rgb)
    return scores, heat, source

def predict_text_explain(text):
    """Classify a fictional note and test the influence of each observed TF-IDF feature."""
    if not (MODELS/"disease_rf.joblib").is_file() or not metadata("text"):
        raise FileNotFoundError("Random Forest model not available. Run training first.")
    pipe = forest()
    tfidf, rf = pipe.named_steps["tfidf"], pipe.named_steps["forest"]
    vector = tfidf.transform([text]).toarray()[0].astype(np.float32)
    indices = np.flatnonzero(vector)
    if not len(indices):
        raise ValueError("The note contains no words represented in this model's vocabulary. Try a synthetic sample.")
    scores = rf.predict_proba(vector[None,:])[0]
    target = int(np.argmax(scores))
    names = tfidf.get_feature_names_out()
    effects = []
    if len(indices) > 1:
        for i in indices:
            masked = vector.copy(); masked[i] = 0
            norm = float(np.linalg.norm(masked))
            if norm <= 0: continue
            after = float(rf.predict_proba((masked/norm)[None,:])[0,target])
            effects.append({"term": str(names[i]), "before":float(scores[target]), "after":after,
                            "drop":float(scores[target])-after})
    effects.sort(key=lambda r:(-r["drop"],r["term"]))
    evidence={"target":str(pipe.classes_[target]).replace("_"," ").title(),"before":float(scores[target]),
              "features":len(indices),"tested":len(effects),"important":[e for e in effects if e["drop"] >= .005][:3]}
    return result_scores(pipe.classes_,scores), metadata("text").get("training_source","unknown"), evidence

def predict_text(text):
    scores, source, _ = predict_text_explain(text)
    return scores, source
