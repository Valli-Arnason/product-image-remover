import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rembg import remove, new_session

BASE_DIR = Path(__file__).resolve().parent
IN_DIR = BASE_DIR / "images"
OUT_DIR = BASE_DIR / "output"
REVIEW_DIR = BASE_DIR / "review"

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".avif"}

PADDING = 40
MIN_OBJECT_AREA = 500
ALPHA_THRESHOLD = 12
EDGE_BLUR = 1.2
SAVE_REVIEW = True

MODEL_NAME = "isnet-general-use"
session = new_session(MODEL_NAME)


def refine_alpha(img: Image.Image) -> Image.Image:
    arr = np.array(img)

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    mask = (alpha > ALPHA_THRESHOLD).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= MIN_OBJECT_AREA:
            clean[labels == i] = 255

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    soft_alpha = cv2.GaussianBlur(filled, (0, 0), EDGE_BLUR)

    out = np.dstack([rgb, soft_alpha])
    return Image.fromarray(out, "RGBA")


def trim_and_pad(img: Image.Image, padding: int) -> Image.Image:
    bbox = img.getbbox()
    if not bbox:
        return img

    img = img.crop(bbox)

    w, h = img.size
    canvas = Image.new("RGBA", (w + padding * 2, h + padding * 2), (255, 255, 255, 0))
    canvas.paste(img, (padding, padding), img)

    return canvas


def save_review_image(img: Image.Image, path: Path):
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    preview = Image.alpha_composite(bg, img)
    preview.convert("RGB").save(path, quality=95)


print(f"Input folder : {IN_DIR}")
print(f"Output folder: {OUT_DIR}")
print(f"Model        : {MODEL_NAME}")

if not IN_DIR.exists():
    print(f"[error] Input folder does not exist: {IN_DIR}")
    raise SystemExit(1)

OUT_DIR.mkdir(parents=True, exist_ok=True)
REVIEW_DIR.mkdir(parents=True, exist_ok=True)

files = [p for p in IN_DIR.iterdir() if p.suffix.lower() in ALLOWED_EXT]

if not files:
    print(f"[warn] No matching files found in {IN_DIR}")
    raise SystemExit(0)

count = 0

for src in files:
    print(f"--- Processing: {src.name}")

    try:
        data = src.read_bytes()

        result = remove(
            data,
            session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )

        img = Image.open(io.BytesIO(result)).convert("RGBA")

        img = refine_alpha(img)
        img = trim_and_pad(img, PADDING)

        alpha = np.array(img.getchannel("A"))
        coverage = np.count_nonzero(alpha > 10) / alpha.size

        if coverage < 0.30:
            print(f"[REVIEW] Suspicious low coverage: {coverage:.1%}")

        out_path = OUT_DIR / f"{src.stem}.png"
        img.save(out_path)

        if SAVE_REVIEW:
            review_path = REVIEW_DIR / f"{src.stem}_review.jpg"
            save_review_image(img, review_path)

        print(f"[OK] Wrote: {out_path}")

        count += 1

    except Exception as e:
        print(f"[error] Failed on {src.name}: {e}")

    print()

print(f"Done. Processed {count} file(s).")