"""Render a README-ready example of the four-stage pipeline using a synthetic scan."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ml.image_processing import decode_image, preprocess, cam_overlay
from ml.predict import predict_image

ROOT = Path(__file__).resolve().parents[1]

def make_preview():
    rgb = decode_image((ROOT/"dataset/images/hemorrhagic_stroke/000.png").read_bytes())
    original, gray, _, binary = preprocess(rgb)
    scores, heat, _ = predict_image(rgb)
    panels = [original, gray, binary, cam_overlay(original, heat)]
    canvas = Image.new("RGB", (1170, 400), "#edf3f6")
    d = ImageDraw.Draw(canvas)
    try:
        title = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
        label = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        title = label = small = ImageFont.load_default()
    d.text((24,16), "Synthetic demo: image processing results", font=title, fill="#123653")
    d.text((24,49), "CNN attribution is illustrative, not a medical lesion mask.", font=small, fill="#516575")
    names = ["Original image", "Grayscale image", "Binary image", "Affected-region visualization"]
    for i, (array, name) in enumerate(zip(panels,names)):
        x = 24 + 286*i
        d.rounded_rectangle((x,82,x+266,380), radius=8, fill="white", outline="#d7e2e8")
        canvas.paste(Image.fromarray(array).convert("RGB"), (x+5,87))
        d.text((x+10,350), name, font=label, fill="#162a3a")
    canvas.save(ROOT/"docs/demo_pipeline.png")
    print("Illustrative result:", scores[0])

if __name__ == "__main__":
    make_preview()
