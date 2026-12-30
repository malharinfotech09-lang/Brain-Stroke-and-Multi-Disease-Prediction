# Explainable AI (XAI): stroke-pattern and disease-category evidence

This feature answers the academic demo question **“Which pattern did the model predict, and why?”** using the actual CNN rather than a chatbot. The bundled CNN was trained on synthetic brain-like phantoms, not real patients. Its labels, scores, and heatmaps are not clinical findings.

## Pipeline

1. A 256 × 256 aspect-preserving raster image is converted to grayscale and denoised, then resized to a normalized 64 × 64 CNN input. Binary thresholding is a separate visualization and is not the CNN input.
2. The CNN returns three softmax scores: normal, hemorrhagic-pattern, and ischemic-pattern.
3. Compare two aggregated groups:
   - `normal_score = p_normal`
   - `stroke_score = p_hemorrhagic + p_ischemic`
4. The greater group is displayed as the model's leaning. If its score is below 65%, the result is marked **Uncertain**. This cutoff was chosen for the academic interface; it is not externally calibrated or a medical decision threshold.
5. **Grad-CAM**: differentiate the winning group score with respect to the final 16 × 16 convolutional feature maps, spatially average the gradients and take the normalized positive weighted combination. Red/orange pixels indicate model attribution for the winning group, not pathology or a lesion mask.
6. **Occlusion sensitivity**: search the 16 × 16 heatmap for the contiguous 4 × 4 window with greatest summed attribution. On the normalized 64 × 64 input this is a 16 × 16 patch. Replace its pixels with the mean intensity of the immediately surrounding one-pixel ring and run the model again. Compare the *same target group score* before and after replacement.

The test displays the before and after scores and their difference in percentage points. A decrease supports the patch's relevance to the model under this perturbation; an increase or small change is reported honestly, not forced into an explanation. A zero-positive heatmap has no patch test. Mean patch and ring intensity are descriptive image statistics, not diagnostic findings. The dashed or white outline marks the computational test patch, not a pathological region.

## Why XAI instead of a generative chatbot?

A language model could generate fluent explanations about an image but could invent clinical reasons that do not correspond to the classifier. Here the explanation is generated deterministically from actual scores, gradients, and a second inference. It makes the evidence inspectable and requires no online model API, server secret or additional cost. **This is XAI, not generative AI.** 

## Implementation

- Django/Python: `ml/predict.py::explain_model_input` and `predict_image_explain`, with `diagnosis/views.py::format_explanation`.
- Static website: `docs/models.js` and `docs/app.js`. The browser computes the same group's Grad-CAM gradient analytically through the Dense, ReLU and global-max-pooling operations and reruns the actual exported CNN on the perturbed input.
- The static and Python implementations use the same trained weights. Minor resize interpolation differences can cause different scores for the same original raster.
- Training metrics remain the original synthetic holdout results (75% image accuracy and 100% text accuracy). No clinical evaluation was performed.

## Measured examples (bundled synthetic data, Python preprocessing)

| Synthetic example | Stroke-group score | Normal-group score | Result | Winning-group score after patch replacement |
| --- | ---: | ---: | --- | ---: |
| Bright-region phantom | 99.95% | 0.05% | Stroke-like pattern | 45.65% |
| Normal phantom | 45.74% | 54.26% | Uncertain — leans normal | 52.50% |
| Dark-region phantom | 51.62% | 48.38% | Uncertain — leans stroke-like | 51.13% |

These scores are calculated from the bundled model on the three practice examples; browser interpolation may cause small differences. In the bright phantom the winning group falls by 54.29 percentage points under the specified patch replacement. This supports the relevance of the artificial region to this synthetic model, but not a medical conclusion.

## Constraints

No diagnosis, lesion boundaries, stroke subtype inference for actual patients, anatomical localization or treatment recommendation is established. Practice image uploads default to optional synthetic CNN inference; uncheck the model option to receive preprocessing only. An uncertain or normal-pattern demo output cannot rule out real stroke. Real medical deployment would require authorized clinical data, independently validated and calibrated models, reviewed segmentation, and expert clinical oversight.

## Multi-Disease — why this prediction?

The Random Forest uses normalized TF-IDF features (unigrams and bigrams). After selecting the highest-scoring class, the application removes one active feature at a time, re-normalizes the remaining vector, and reruns the same forest. It reports up to three features that cause the largest decrease in the selected class score (minimum 0.5 percentage points). For example, on a fictional diabetes note, removing the feature “increased thirst” lowers the model score from 100% to 92%. This is a controlled model perturbation, not a diagnosis or causal claim. Ordinary words may affect the output because the model learned shortcuts from repetitive synthetic notes. If no feature passes the reporting threshold, the interface explicitly says so.

Both modules provide computational explainability without needing a generative AI API. Model scores are not calibrated probabilities for real patients.
