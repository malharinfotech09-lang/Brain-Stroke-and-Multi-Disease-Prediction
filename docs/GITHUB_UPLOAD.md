# Upload and host the complete Multidisease project

## Repository details

- **Name:** `brain-stroke-multidisease-prediction`
- **Description:** Educational Django and browser-based AI prototype for grayscale/binary brain scan preprocessing, CNN Grad-CAM visualization and TF-IDF/Random Forest disease text classification.
- **Topics:** `django`, `python`, `opencv`, `cnn`, `random-forest`, `machine-learning`, `image-processing`, `nlp`, `github-pages`.

## Step 1 — Extract

Extract the project ZIP to a folder. The root folder must contain `manage.py`, `README.md`, `docs/`, `dataset/`, `models/` and the other source files. Do not upload the ZIP itself as your repository contents.

The complete package includes synthetic training images, fictional notes, trained demonstration models, the Django application and the animated browser-only frontend. Do not add real patient scans or records. Keep your repository private until your team approves making the synthetic academic prototype public.

## Step 2 — Upload on GitHub

Create an empty GitHub repository named `brain-stroke-multidisease-prediction`. In the terminal in the extracted folder, run:

```bash
git init
git add .
git status
git commit -m "Complete Multidisease project with interactive frontend"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/brain-stroke-multidisease-prediction.git
git push -u origin main
```

Replace YOUR_USERNAME with your GitHub username. Sign in using Git Credential Manager or GitHub CLI as prompted. Do not paste passwords or tokens into files or URLs.

You can also use the repository's Add file > Upload files interface; preserve all subdirectories and hidden files, notably `.github/`, `.gitignore`, and `docs/.nojekyll`. The terminal method is more reliable for hundreds of dataset files.

## Step 3 — Host the animated frontend

1. Open the new repository in GitHub.
2. Open **Settings** > **Pages**.
3. Under Build and deployment, choose **Deploy from a branch**.
4. Select the **main** branch and **/docs** folder, then Save.
5. Wait until GitHub reports the deployment URL. The expected URL format is:

```text
https://YOUR_USERNAME.github.io/brain-stroke-multidisease-prediction/
```

This is the URL to add to your portfolio as a **Live Demo**. The repository URL is the separate **Source Code** link. The GitHub Pages frontend doesn't need Python, a backend or authentication. It contains working exported browser models and synthetic examples.

GitHub Pages availability depends on your repository visibility and GitHub plan. If Pages is not available on a private repository, keep it private until you have team approval to make this educational project public.

## Full Django application

GitHub Pages cannot run Django, TensorFlow Python or SQLite. The animated frontend is self-contained and performs image processing and model inference in the browser. If you also want to demonstrate database-backed registration/login, run the Django backend locally using the root README or deploy it separately on a Python-compatible hosting service.

## Portfolio description

**Brain Stroke Detection & Multi-Disease Prediction System** — An educational multimodal AI application that demonstrates brain-scan preprocessing, CNN classification and Grad-CAM visualization alongside TF-IDF and Random Forest text classification. Includes an animated, browser-based interactive demo and an independent Django application with user authentication, reproducible synthetic data and training scripts.

All outputs are synthetic-data demonstrations, not medical diagnoses or validated lesion segmentations.
