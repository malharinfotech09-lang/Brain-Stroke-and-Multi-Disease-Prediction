# Brain Stroke Detection and Multi-Disease Prediction System

A complete **academic prototype** based on the project presentation, including a Django application and a deploy-ready animated, browser-based frontend.

**Educational research only.** The provided models are trained on invented demonstration data; their outputs and highlights are not medical diagnoses or verified lesion locations. Never upload identifiable patient data.

## Start here: live demo and GitHub Pages

This single repository includes everything needed for both workflows.

| Option | Start or host |
| --- | --- |
| Animated standalone frontend | Open [docs/index.html](docs/index.html) in your browser; no installation needed |
| GitHub Pages | Upload the entire repository, then choose **Settings → Pages → Deploy from a branch → main → /docs** |
| Full Django application | Follow the Python quick start below; includes registration/login and SQLite |
| Training and evaluation | Use the included dataset and model scripts |

Once Pages publishes your repository, use the reported URL as your portfolio Live Demo button, and link the GitHub repository as Source Code. See the [complete GitHub publishing guide](docs/GITHUB_UPLOAD.md).

### Animated web demo

- Click **Try the live demo** to process a synthetic brain scan and fictional note.
- Watch the animated original, grayscale, binary and region visualization stages.
- Change the threshold interactively, upload an approved non-identifying PNG/JPG, or choose a synthetic scan.
- Explore CNN stroke-vs-normal group scores, Grad-CAM attention, an actual occlusion sensitivity test, and Random Forest classification in the browser.
- Export the four-stage output as PNG.

The static frontend uses exported weights and decision trees from the trained synthetic models. Browser preprocessing may differ slightly from OpenCV resizing; tested inference matches the Python model outputs on identical fixture inputs. The static version has no Django login/database and sends no input to a server. See [frontend details](docs/FRONTEND.md).

## Features

- User registration, login and logout (Django authentication + SQLite).
- Upload a PNG/JPG brain scan or select built-in synthetic scan examples.
- Four displayed stages: **original → grayscale → binary → affected-region visualization**.
- CNN (TensorFlow/Keras) with three illustrative classes: normal brain, hemorrhagic stroke and ischemic stroke.
- **Explainable AI (XAI):** predicts the higher stroke-vs-normal group, flags low score separation, visualizes group-targeted Grad-CAM, and checks the highlighted patch with occlusion sensitivity. When CNN is disabled, shows a threshold-pixel overlay. Neither is a lesion segmentation.
- Text entry, TXT upload, or fictional note samples; TF-IDF + Random Forest classifies one of five example disease categories.
- Unified dashboard: submit image and text simultaneously or independently.
- Included synthetic dataset, model checkpoints, evaluation reports and automated tests.

## Quick start

Use Python **3.11 or 3.12** (tested with 3.12 on Linux). Download and extract this project. Open a terminal in the folder containing `manage.py`.

### Windows (VS Code / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

If PowerShell prevents activation, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.\.venv\Scripts\python.exe manage.py migrate` and `.\.venv\Scripts\python.exe manage.py runserver`.

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open **http://127.0.0.1:8000/**, select Create an account, then log in. TensorFlow is a large download, so initial installation can take time. CPU is sufficient for the bundled demo. The local SQLite database is created during migration.

### Try the demo

Choose **Brain Stroke**, select **Bright-region phantom (hemorrhagic class)**, and run brain stroke analysis. The four processing stages, YES/NO model leaning, uncertainty status and model evidence appear. Switch to **Multi-Disease**, choose a fictional note, and run multi-disease analysis to see the winning class and the word/phrase removal explanation. The synthetic CNN checkbox starts enabled for practice images; uncheck it to run preprocessing only. Never use this demonstration for real medical decisions.

## Example output

![Four stages on a synthetic test phantom: original, grayscale, binary image, CNN attribution](docs/demo_pipeline.png)

## Workflow

```text
Image upload/sample
  -> aspect-preserving resize (256 x 256)
  -> grayscale -> Gaussian blur -> binary threshold (default 127)
  -> overlay (threshold pixels)
                 |
                 +-> normalized 64 x 64 grayscale -> CNN -> Grad-CAM
  -> four-stage visualization + optional illustrative class scores + XAI evidence

Text note / TXT file / example
  -> tokenization + TF-IDF (unigrams/bigrams)
  -> Random Forest -> illustrative disease-category scores

Both outputs are displayed together; there is no clinical fusion or decision rule.
```

## Why the models predict a category

Rather than using a generative chatbot to invent a diagnosis, the project calculates model-grounded XAI evidence. The two stroke class scores are added and compared with normal. A winning group below the illustrative 65% demo cutoff is labeled uncertain, with its orientation indicated. Group-targeted Grad-CAM visualizes positive attribution, then a 16 × 16 patch of the normalized 64 × 64 input is replaced by its surrounding mean intensity; the model is run again and the before/after score change is reported. The explanation is programmatically derived from these values and is not generative AI.

The Multi-Disease module also independently removes each active TF-IDF feature, re-normalizes the remaining vector, and runs the forest again. It displays the strongest score decreases for the originally selected disease category. These are learned associations, not clinical causes.

Read [XAI methodology](docs/XAI.md) for formulas, example outputs, and limitations. No API key or online LLM is required, making it deployable to GitHub Pages.

## Dataset

Bundled `dataset/` contains 240 mathematical phantoms (80 each of three labels), three example synthetic masks, and 400 fictional notes (80 each of five disease categories). **No real patient data is included.** See [dataset README](dataset/README.md) and [external dataset sources & preparation](docs/DATASETS.md).

## Model training

Pretrained **demo-only** checkpoints are already present in `models/`. To regenerate and train:

```bash
python -m ml.generate_dataset --count 80 --seed 42
python -m ml.training --epochs 20
```

After retraining, synchronize the trusted synthetic browser checkpoints with `python tools/export_browser_models.py` (for the original synthetic-data models only). Then rerun browser-model parity tests.

To train just one module, add `--module image` or `--module text`. An approximately 80:20 group-level split is used. For external research data, use a separate authorized dataset and model directory as described in [docs/DATASETS.md](docs/DATASETS.md). Restart the development server after replacing checkpoints.

### Bundled evaluation (synthetic only)

| Model | Total | Held-out | Accuracy | Scope |
|---|---:|---:|---:|---|
| CNN | 240 | 48 | 75.00% | Artificial image regions |
| TF-IDF + RF | 400 | 79 | 100.00% | Repetitive fictional notes |

The CNN macro one-vs-rest AUROC is about 0.898 on the synthetic holdout. The text split holds out complete combinations of symptoms. The scores do not imply real-world reliability: the images are simplistic, some image classes were confused, and text patterns are highly repetitive. See the complete confusion matrices, recall, precision, F1 and specificity in `models/image_metrics.json` and `models/text_metrics.json`.

## Folder structure

```text
multidisease/
├── manage.py
├── config/                 # Django settings and URLs
├── diagnosis/              # Forms, views, templates, static CSS/JS
├── ml/
│   ├── generate_dataset.py # Reproducible synthetic data
│   ├── image_processing.py # OpenCV preprocessing and overlay
│   ├── training.py         # CNN and Random Forest training
│   └── predict.py          # Inference and Grad-CAM
├── dataset/                # PNGs, manifests, notes and examples
├── models/                 # Trained demo checkpoints, metrics
├── docs/                   # GitHub Pages site (index.html, CSS, JS); data and architecture guides
├── tools/                  # Export trained demo models for the browser
├── tests/                  # Django and browser model/processing tests
├── .github/workflows/      # CI workflow
├── .gitignore
└── requirements.txt
```

## Tests

```bash
python manage.py check
python manage.py test tests
node tests/frontend/model-parity.cjs
node tests/frontend/processing.cjs
```

Tests cover thresholding, invalid images, group-aware splitting, model inference, Grad-CAM, auth, upload-only preprocessing, and combined dashboard submission.

## Deployment / GitHub

See [GitHub publication guide](docs/GITHUB_UPLOAD.md) for the repo name, description, topics and commands. GitHub Pages hosts the static browser demo under docs/; the Django app requires separate Python hosting. Local development settings use a demo secret and DEBUG mode. A public deployment needs proper secrets, allowed hosts, HTTPS, operational/privacy controls, and additional security review; this repository is not built for real patient care.

[Detailed project architecture and objectives](docs/PROJECT_DETAILS.md) · [External dataset guide](docs/DATASETS.md)
