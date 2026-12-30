# Project details

## Title
Brain Stroke Detection and Multi-Disease Prediction System (Multidisease Lab)

## Problem statement
Build a unified academic prototype for exploring two data modalities: raster brain scans and textual medical-style records. Automate image preprocessing and demonstrate independent model inference.

## Objectives
- Register and log in securely using Django authentication and SQLite.
- Accept a JPEG/PNG file and show original, grayscale, binary and affected-region visualization.
- Implement convolutional neural network training/inference for three illustrative brain-image classes.
- Classify fictional notes using TF-IDF plus Random Forest.
- Present both module results together; report held-out evaluation metrics without overstating clinical performance.

## Architecture
```mermaid
flowchart TD
  U[User] --> A[Django registration / login]
  A --> D[Analysis dashboard]
  D --> I[Image upload or synthetic sample]
  D --> T[Text note or TXT sample]
  I --> P[Resize, grayscale, Gaussian blur]
  P --> B[Binary threshold]
  P --> C[CNN inference on normalized grayscale]
  C --> G[Stroke vs normal group + Grad-CAM]
  G --> X[Occlusion test and uncertainty explanation]
  X --> O
  B --> R[Four-stage image display]
  G --> R
  T --> F[TF-IDF features]
  F --> RF[Random Forest classification]
  R --> O[Combined results view]
  RF --> O
  A --> DB[(SQLite users and sessions)]
```
**Note:** binary image is shown after noise reduction. The CNN uses normalized grayscale, not a thresholded image, so it retains intensity information. Grad-CAM indicates attribution from CNN, not a clinical lesion mask. When classification is disabled, the fourth panel shows threshold-selected pixels.

## Module mapping
| PPT component | Code |
| --- | --- |
| Registration / login | `config/urls.py`, `diagnosis/views.py`, Django auth |
| Image preprocessing | `ml/image_processing.py` |
| CNN training | `ml/training.py::train_image` |
| Explainable AI (Grad-CAM and occlusion) | `ml/predict.py::predict_image_explain`; browser `docs/models.js` |
| Text preprocessing and RF | `ml/training.py::train_text` |
| Interface and integration | `diagnosis/templates/diagnosis/dashboard.html` |
| Evaluation | `models/*_metrics.json` |
| Synthetic dataset | `dataset/`, `ml/generate_dataset.py` |

## Implementation details
- Grayscale conversion: OpenCV RGB2GRAY.
- Noise reduction: 3 × 3 Gaussian filtering.
- Binary threshold: pixel > 127 -> 255, otherwise 0 (adjustable).
- CNN: 64 × 64 × 1 grayscale input → Conv2D(16) → MaxPool → Conv2D(32) → MaxPool → Conv2D(64) → GlobalMaxPool → Dense(32) → Dense(3, softmax).
- XAI: group score comparison, illustrative 65% uncertainty cutoff, group-targeted Grad-CAM and adjoining-ring occlusion; see [XAI methodology](XAI.md).
- Text: lowercase/tokenization, unigram and bigram TF-IDF, 150-tree balanced Random Forest; preserves negation terms.
- Training/test: 80/20 group split, seed 42; no shared image groups or repeated symptom-combination groups between splits.
- SQLite stores authentication users/sessions; images and notes are processed in memory, not saved to database.
- Evaluation output: accuracy, per-class precision/recall (sensitivity)/F1, specificity, confusion matrix; CNN macro one-vs-rest AUROC.

## Limitations / future scope
Synthetic data is deliberately simple. Scores are demonstration class outputs, not clinical probabilities. Classifier categories are exclusive, not a true multilabel diagnosis. Imaging is raster 2D, not full CT/MRI volumes. A clinically meaningful affected region would require reviewed segmentation masks, a supervised segmentation model (e.g. U-Net) and independent validation. Next steps include modality-specific data preprocessing, approved clinical datasets, external validation, calibrated predictions, privacy/security review and professional oversight.
