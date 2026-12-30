# Apply this update to your existing GitHub project

1. Extract this ZIP directly into your existing project root (the folder containing README.md, docs, ml, dataset and .git); choose Replace when prompted.
2. Open that folder in VS Code. In the integrated terminal, run:

   git add .
   git commit -m "Separate Brain Stroke and Multi-Disease with XAI explanations"
   git push

3. The existing GitHub Pages configuration (main branch, /docs folder) will rebuild. 

For a local demo, open docs/index.html or run python -m http.server 8000 --directory docs and visit http://localhost:8000.

The models remain educational synthetic-data checkpoints. Do not use the displayed model leaning, scores or highlighted region to diagnose or rule out stroke or other disease.
