# Dataset acquisition and responsible use

## Included dataset (ready to use)
The bundled `dataset/` is a fully synthetic demonstration dataset, with 240 brain-like phantoms and 400 fictional notes. It allows the demo to run without access credentials or medical data. It is not clinically representative.

## External research datasets (not distributed here)
Download directly from the original publisher under its current terms. These are starting points, not a ready-made combined three-class dataset.

| Source | Use / limits |
| --- | --- |
| [ISLES 2022 MRI stroke lesion segmentation](https://zenodo.org/records/7153326) | Expert-annotated ischemic stroke MRI cases. Includes annotation for lesion segmentation. It does not supply all three target classes. |
| [RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection/data) | CT images and hemorrhage labels/subtypes. An absence of hemorrhage is **not** equivalent to a normal brain scan. Follow competition access and distribution terms. |
| [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/) | Deidentified clinical notes available under credentialed access and license requirements. Disease targets must be derived and vetted from appropriate linked labels; avoid using diagnosis text from after the intended prediction time. Do not redistribute restricted records. |

## Prepare a research dataset
1. Obtain institutional approval/authorization where relevant and follow data-use agreements. Keep original data in `dataset/private/` and outside your public Git repository. Do not upload patient data.
2. Use modality-specific preprocessing and a reviewed conversion procedure to export approved 2D raster PNG/JPEG images; the current demo does not read DICOM or NIfTI.
3. Do not merge a CT hemorrhage-only source with MRI ischemic-only data uncritically: the model can learn modality/site rather than pathology. Obtain suitable reviewed labels for every class and use independent sites/patients for evaluation. A normal control class requires verified normal controls.
4. Place approved images beneath a private dataset directory and create `image_manifest.csv` with:

```csv
file,label,group_id
images/normal_brain/example.png,normal_brain,subject_001
images/hemorrhagic_stroke/example.png,hemorrhagic_stroke,subject_002
images/ischemic_stroke/example.png,ischemic_stroke,subject_003
```

The sample rows illustrate schema only; provide many distinct subjects for each class. Every image/slice from the same patient must share the same group identifier.
5. Provide `disease_text.csv` with `text,disease,group_id`; use patient group IDs, only approved de-identified notes, mutually exclusive reviewed categories for this single-label prototype, and avoid target leakage.
6. Train independent research checkpoints in an ignored directory:

```bash
python -m ml.training --data dataset/private --output models/private --source external_research --epochs 20
```

To use private checkpoints locally, set `MULTIDISEASE_MODELS` to the absolute path of `models/private` before starting Django. Do not publish them without checking the applicable data license and privacy requirements.

**Clinical readiness is outside the scope of this project.** Clinical use would require external validation, modality-aware models, independently verified lesion segmentation, calibration, bias/safety review, and applicable approvals.
