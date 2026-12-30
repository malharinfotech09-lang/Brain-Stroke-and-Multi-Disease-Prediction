"""Train independently evaluated CNN and TF-IDF/Random Forest models."""
from pathlib import Path
import argparse
import csv
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from ml.generate_dataset import CLASSES
from ml.image_processing import decode_image, model_input, MODEL_SIZE

ROOT = Path(__file__).resolve().parents[1]

def group_split(labels, groups):
    """80/20 split by group, preventing duplicate patient/group leakage."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    all_labels = set(labels)
    splitter = GroupShuffleSplit(n_splits=30, test_size=.2, random_state=42)
    for train, test in splitter.split(labels, labels, groups):
        if set(labels[train]) == set(labels[test]) == all_labels:
            return train, test
    raise ValueError("Could not create disjoint train/test groups containing every label; add more groups.")

def metrics(y, pred, classes, inputs, group_count):
    matrix = confusion_matrix(y, pred, labels=list(classes))
    specificity = {}
    for i, label in enumerate(classes):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i, :].sum() - tp
        tn = matrix.sum() - tp - fp - fn
        specificity[label] = float(tn / (tn + fp)) if tn + fp else None
    return {
        "test_records": len(y), "total_records": inputs, "test_groups": group_count,
        "report": classification_report(y, pred, labels=list(classes), output_dict=True, zero_division=0),
        "confusion_matrix": matrix.tolist(), "specificity_one_vs_rest": specificity,
        "class_order": list(classes),
    }

def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def train_image(data_dir, out, epochs, source):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    rows = read_rows(data_dir/"image_manifest.csv")
    if set(r["label"] for r in rows) != set(CLASSES):
        raise ValueError(f"Image manifest must contain all three labels: {CLASSES}")
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    if not all(groups): raise ValueError("Missing image group_id.")
    x = np.stack([model_input(decode_image((data_dir/r["file"]).read_bytes())) for r in rows])
    y = np.array([CLASSES.index(label) for label in labels])
    train, test = group_split(labels, groups)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(MODEL_SIZE, MODEL_SIZE, 1)),
        tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same", name="last_conv"),
        tf.keras.layers.GlobalMaxPooling2D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # Explicit batches avoid platform-specific tf.data thread pools.
    rng = np.random.default_rng(42)
    for e in range(epochs):
        epoch_losses, epoch_sizes = [], []
        order = rng.permutation(train)
        for start in range(0, len(order), 16):
            idx = order[start:start+16]
            model.reset_metrics()
            result = model.train_on_batch(x[idx], y[idx], return_dict=True)
            epoch_losses.append(result['loss']); epoch_sizes.append(len(idx))
        print(f"CNN epoch {e+1}/{epochs}: weighted mean batch loss {np.average(epoch_losses, weights=epoch_sizes):.3f}", flush=True)
    scores = model(x[test], training=False).numpy()
    pred = np.array(CLASSES)[scores.argmax(axis=1)]
    report = metrics(labels[test], pred, CLASSES, len(rows), len(set(groups[test])))
    report["macro_ovr_auroc"] = float(roc_auc_score(y[test], scores, multi_class="ovr", average="macro", labels=list(range(len(CLASSES)))))
    model.save(out/"stroke_cnn.keras")
    report["training_source"] = source
    report["epochs"] = epochs
    report["training_groups"] = len(set(groups[train]))
    (out/"image_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

def train_text(data_dir, out, source):
    rows = read_rows(data_dir/"disease_text.csv")
    labels = np.array([r["disease"] for r in rows]); texts = np.array([r["text"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    if not all(groups) or not all(texts) or len(set(labels)) < 2: raise ValueError("Text needs content, groups and two or more labels.")
    train, test = group_split(labels, groups)
    # Retain negation words (e.g. "no", "not") rather than indiscriminate stopword removal.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=1, strip_accents="unicode")),
        ("forest", RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced", n_jobs=1)),
    ])
    pipeline.fit(texts[train], labels[train])
    classes = pipeline.classes_.tolist()
    report = metrics(labels[test], pipeline.predict(texts[test]), classes, len(rows), len(set(groups[test])))
    report["training_source"] = source
    report["training_groups"] = len(set(groups[train]))
    joblib.dump(pipeline, out/"disease_rf.joblib")
    (out/"text_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT/"dataset")
    p.add_argument("--output", type=Path, default=ROOT/"models")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--module", choices=["both","image","text"], default="both")
    p.add_argument("--source", choices=["synthetic_demo","external_research"], default="synthetic_demo")
    args = p.parse_args()
    if args.epochs < 1: p.error("Epochs must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.module in ("both","image"):
        report = train_image(args.data, args.output, args.epochs, args.source)
        print("Image held-out accuracy:", report["report"]["accuracy"])
    if args.module in ("both","text"):
        report = train_text(args.data, args.output, args.source)
        print("Text held-out accuracy:", report["report"]["accuracy"])
