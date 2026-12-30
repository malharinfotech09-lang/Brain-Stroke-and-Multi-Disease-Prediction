# Synthetic demonstration dataset

**Both datasets are invented and non-clinical. No real medical images, patient records, or validated disease annotations are included.** The data illustrates the application workflow only.

## Image dataset

- 240 grayscale PNG brain-like mathematical phantoms, 96 × 96 pixels, 80 per class.
- `normal_brain`: no added region; `hemorrhagic_stroke`: an artificial bright region; `ischemic_stroke`: an artificial dark region.
- `image_manifest.csv`: `file,label,group_id`. Each file is relative to the dataset folder.
- `example_masks/`: three example ground-truth masks for the *added synthetic shape only*. These are not medical lesion masks.
- Source: reproducible procedural generator `ml/generate_dataset.py` in the project (seed 42, 80 images per class). No external scan or patient data was used.

## Text dataset

`disease_text.csv`: 400 fictional records, 80 per category (anemia, asthma, diabetes, hypertension, migraine). Columns:

| Column | Use |
|---|---|
| text | Fictional practice note |
| disease | Target category for the classifier |
| group_id | Symptom-combination group; use for leakage-resistant train/test split |

Text is generated from hand-written educational token patterns. Repeated combinations are grouped before splitting. Labels are artificial and should not be treated as clinical ground truth. All categories use the same note framing; wording is highly repetitive, so high evaluation scores do not establish generalization.

## Reproduce

From the project root:

```bash
python -m ml.generate_dataset --count 80 --seed 42
```

For real research-source links and data preparation guidance, read `docs/DATASETS.md` in the project.
