"""Generate fictional, non-clinical scan phantoms and text records."""
from pathlib import Path
import argparse
import csv
import itertools
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("normal_brain", "hemorrhagic_stroke", "ischemic_stroke")
TEXT_PATTERNS = {
    "diabetes": ["increased thirst", "frequent urination", "blurred vision", "persistent fatigue", "unexplained weight change", "dry mouth"],
    "hypertension": ["elevated blood pressure reading", "repeated high blood pressure measurement", "blood pressure monitoring", "raised systolic pressure", "raised diastolic pressure", "routine blood pressure check"],
    "asthma": ["episodes of wheezing", "chest tightness", "cough after exercise", "breathlessness", "nighttime cough", "intermittent noisy breathing"],
    "migraine": ["one-sided headache", "sensitivity to bright light", "throbbing head pain", "nausea with headache", "sensitivity to sound", "visual disturbances"],
    "anemia": ["low energy", "pale appearance", "reduced exercise tolerance", "lightheadedness", "low hemoglobin finding", "tiredness on exertion"],
}

def phantom(rng, label, n=96):
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    cx, cy = rng.uniform(-.04, .04, 2)
    x, y = xx-cx, yy-cy
    radius = np.sqrt((x/.76)**2 + (y/.89)**2)
    brain = radius < .91
    skull = (radius >= .94) & (radius < 1.02)
    texture = (106 + 13*np.sin(x*19)*np.cos(y*14) + 9*np.sin(radius*23))
    img = rng.normal(5, 2, (n,n))
    img[brain] = texture[brain] + rng.normal(0, 5, brain.sum())
    img[skull] = rng.normal(207, 9, skull.sum())
    ventricle = ((np.abs(x)-.11)/.08)**2 + ((y+.04)/.22)**2 < 1
    img[brain & ventricle] -= 38
    mask = np.zeros((n,n), dtype=bool)
    if label != "normal_brain":
        side = rng.choice([-1,1])
        lx, ly = side*rng.uniform(.24,.43), rng.uniform(-.34,.34)
        mask = (((x-lx)/rng.uniform(.12,.20))**2 + ((y-ly)/rng.uniform(.11,.19))**2 < 1) & brain
        shift = 102 if label == "hemorrhagic_stroke" else -78
        img[mask] += shift
    return np.clip(img,0,255).astype(np.uint8), (mask*255).astype(np.uint8)

def generate(output, count=80, seed=42):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for label in CLASSES:
        folder = output / "images" / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            im, mask = phantom(rng, label)
            rel = f"images/{label}/{i:03d}.png"
            Image.fromarray(im).save(output/rel)
            rows.append((rel, label, f"phantom_{label}_{i:03d}"))
            if i == 0:
                target = output/"example_masks"
                target.mkdir(exist_ok=True)
                Image.fromarray(mask).save(target/f"{label}.png")
    with (output/"image_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["file","label","group_id"]); writer.writerows(rows)
    with (output/"disease_text.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["text","disease","group_id"])
        for label, symptoms in TEXT_PATTERNS.items():
            combos = list(itertools.combinations(symptoms, 3)) + list(itertools.combinations(symptoms, 4))
            for i in range(count):
                chosen = list(combos[i % len(combos)])
                rng.shuffle(chosen)
                intro = rng.choice(["Fictional record:", "Synthetic example:", "Practice note:", "Demo record:"])
                extra = rng.choice(["recorded today", "noted at review", "reported in fictional chart", "documented for practice"])
                writer.writerow([f"{intro} {'; '.join(chosen)}; {extra}.", label, f"text_{label}_{i % len(combos):03d}"])
    print(f"Generated {len(rows)} images and {len(TEXT_PATTERNS)*count} fictional text records at {output}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"dataset")
    p.add_argument("--count", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.count < 10: p.error("--count must be at least 10")
    generate(args.output, args.count, args.seed)
