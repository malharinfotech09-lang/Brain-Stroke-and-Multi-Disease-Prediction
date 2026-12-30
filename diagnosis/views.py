import csv
import logging
from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from ml.image_processing import decode_image, preprocess, threshold_overlay, cam_overlay, image_uri
from ml.predict import predict_image_explain, predict_text_explain, metadata
from diagnosis.forms import AnalysisForm

logger = logging.getLogger(__name__)

def register(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    form = UserCreationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        login(request, form.save())
        return redirect("dashboard")
    return render(request, "diagnosis/register.html", {"form": form})

def example_note(label):
    with (settings.BASE_DIR/"dataset"/"disease_text.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["disease"] == label: return row["text"]
    raise ValueError("Synthetic note not found. Generate the dataset first.")

def format_explanation(evidence):
    fmt = lambda v: f"{v*100:.2f}%"
    group = "stroke-like" if evidence["is_stroke"] else "normal"
    verdict = f"Uncertain — leans {group} pattern" if evidence["uncertain"] else ("Stroke-like pattern" if evidence["is_stroke"] else "Normal-like pattern")
    reason = f"The CNN assigns {fmt(evidence['stroke'])} of its class score to the two stroke categories combined and {fmt(evidence['normal'])} to normal. "
    reason += "Neither group reaches the illustrative 65% cutoff, so the demo reports uncertainty." if evidence["uncertain"] else f"The {group} group has the higher score and passes the illustrative 65% cutoff."
    out = {"answer": "YES" if evidence["is_stroke"] else "NO", "verdict": verdict, "reason": reason, "stroke": fmt(evidence["stroke"]), "normal": fmt(evidence["normal"]),
           "uncertain": evidence["uncertain"], "region": None}
    if evidence["region"]:
        r = evidence["region"]; change = f"{abs(r['drop']*100):.2f} percentage points"
        if r["drop"] > .01:
            effect = f"Replacing that patch with its neighboring grayscale average lowered the {group} group score by {change}. This supports the patch's relevance to this model."
        elif r["drop"] < -.01:
            effect = f"Replacing the highlighted patch increased the {group} group score by {change}. This perturbation does not support a simple causal explanation."
        else:
            effect = f"The group score changed by only {change}. This perturbation offers weak evidence that the patch influences the decision."
        out["region"] = {"location": r["location"], "before": fmt(r["before"]), "after": fmt(r["after"]),
                         "patch_mean": f"{r['patch_mean']:.1f}", "ring_mean": f"{r['ring_mean']:.1f}", "effect": effect}
    return out

def run_image(data):
    synthetic = bool(data.get("sample"))
    raw = (settings.BASE_DIR/"dataset"/"images"/data["sample"]/"000.png").read_bytes() if synthetic else data["scan"].read()
    original, gray, _, binary = preprocess(decode_image(raw), data["threshold"])
    overlay = threshold_overlay(original, binary)
    description = "Threshold-selected pixels (orange). This is not an identified stroke or infected region."
    result = {"threshold": data["threshold"], "synthetic": synthetic, "scores": None}
    if synthetic or data.get("demo_model"):
        try:
            scores, heat, source, evidence = predict_image_explain(decode_image(raw))
            overlay = cam_overlay(original, heat)
            description = "Grad-CAM attribution (orange/red) for the winning stroke-vs-normal group; the white box is the occlusion test patch, not a segmented lesion."
            if evidence["region"]:
                import cv2
                r = evidence["region"]
                x, y, side = r["x"]*4, r["y"]*4, r["size"]*4
                cv2.rectangle(overlay, (x+1,y+1), (x+side-2,y+side-2), (235,250,255), 1)
            result.update(scores=scores, top=scores[0], source=source, model_message=None, xai=format_explanation(evidence))
        except (FileNotFoundError, ImportError) as exc:
            result["model_message"] = str(exc)
        except Exception:
            logger.exception("Image model inference failed.")
            result["model_message"] = "CNN inference is unavailable. Preprocessing still succeeded; check the model files and environment."
    result["description"] = description
    result["stages"] = [
        {"title": "Original image", "image": image_uri(original), "subtitle": "Resized with aspect ratio preserved"},
        {"title": "Grayscale", "image": image_uri(gray), "subtitle": "Intensity from 0–255"},
        {"title": "Binary image", "image": image_uri(binary), "subtitle": f"Gaussian blur, threshold {data['threshold']}"},
        {"title": "Affected-region visualization", "image": image_uri(overlay), "subtitle": "Illustrative highlight only"},
    ]
    return result

def run_text(data):
    if data.get("text_sample"):
        text = example_note(data["text_sample"])
    elif data.get("note_file"):
        try:
            text = data["note_file"].read().decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("Use a UTF-8 plain text file.") from exc
    else:
        text = data["note"].strip()
    if not text or len(text)>3000:
        raise ValueError("Text needs 1–3,000 characters.")
    scores, source, evidence = predict_text_explain(text)
    fmt = lambda v: f"{100*v:.2f}%"
    features = [{"term": e["term"], "before":fmt(e["before"]), "after":fmt(e["after"]), "drop":f"{100*e['drop']:.2f}"}
                for e in evidence["important"]]
    explanation = {"target": evidence["target"], "score": fmt(evidence["before"]), "features": features, "tested":evidence["tested"]}
    return {"scores": scores, "top": scores[0], "note": text, "source": source, "xai":explanation}

@login_required
@never_cache
def dashboard(request):
    form = AnalysisForm(request.POST or None, request.FILES or None)
    active = "multi" if (request.POST.get("module") or request.GET.get("module")) == "multi" else "brain"
    context = {"form": form, "image_metrics": metadata("image"), "text_metrics": metadata("text"), "active_module":active}
    if request.method == "POST" and form.is_valid():
        data = form.cleaned_data
        if data.get("scan") or data.get("sample"):
            try:
                context["image_result"] = run_image(data)
            except (ValueError, OSError) as exc:
                context["image_error"] = str(exc)
        if data.get("note") or data.get("note_file") or data.get("text_sample"):
            try:
                context["text_result"] = run_text(data)
            except (ValueError, FileNotFoundError, ImportError) as exc:
                context["text_error"] = str(exc)
            except Exception:
                logger.exception("Text model inference failed.")
                context["text_error"] = "Random Forest inference is unavailable. Check the model files and environment."
    return render(request, "diagnosis/dashboard.html", context)

# Both module URLs use the common, optionally combined workspace.
image_analysis = dashboard
text_analysis = dashboard
