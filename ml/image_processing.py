"""Raster scan preprocessing and explanatory visualizations, not a lesion segmenter."""
import base64
from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DISPLAY_SIZE = 256
MODEL_SIZE = 64
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000

def decode_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a non-empty PNG or JPEG image no larger than 8 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as src:
                if src.format not in {"PNG", "JPEG"}:
                    raise ValueError("Only PNG and JPEG raster images are supported.")
                if src.width * src.height > MAX_PIXELS:
                    raise ValueError("Image is too large (maximum 20 megapixels).")
                return np.asarray(ImageOps.exif_transpose(src).convert("RGB")).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("The file is not a readable PNG or JPEG image.") from exc

def letterbox(rgb, size=DISPLAY_SIZE):
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y, x = (size-h)//2, (size-w)//2
    canvas[y:y+h, x:x+w] = resized
    return canvas

def preprocess(rgb, threshold=127):
    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")
    original = letterbox(rgb)
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(denoised, threshold, 255, cv2.THRESH_BINARY)
    return original, gray, denoised, binary

def model_input(rgb):
    _, _, denoised, _ = preprocess(rgb)
    return (cv2.resize(denoised, (MODEL_SIZE, MODEL_SIZE), interpolation=cv2.INTER_AREA)
            .astype(np.float32) / 255.0)[..., None]

def threshold_overlay(original, binary):
    """Highlight selected pixels, not an identified biological abnormality."""
    mask = binary > 0
    result = original.copy()
    result[mask] = (0.55 * original[mask] + 0.45 * np.array([255, 85, 48])).astype(np.uint8)
    return result

def cam_overlay(original, heatmap):
    heat = cv2.resize(heatmap.astype(np.float32), original.shape[1::-1])
    heat = np.clip(heat, 0, 1)
    colors = np.zeros_like(original, dtype=np.float32)
    colors[..., 0] = 255
    colors[..., 1] = 110 * (1 - heat)
    alpha = (0.8 * heat)[..., None]
    return np.clip(original * (1-alpha) + colors * alpha, 0, 255).astype(np.uint8)

def image_uri(array):
    buf = BytesIO()
    Image.fromarray(array).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
