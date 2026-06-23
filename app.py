import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from rembg import remove, new_session


PADDING = 40
MIN_OBJECT_AREA = 500
ALPHA_THRESHOLD = 12
EDGE_BLUR = 1.2


@st.cache_resource
def load_session(model_name: str):
    return new_session(model_name)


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


def make_preview(img: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def process_image(uploaded_file, model_name: str, padding: int, use_alpha_matting: bool):
    session = load_session(model_name)
    data = uploaded_file.read()

    result = remove(
        data,
        session=session,
        alpha_matting=use_alpha_matting,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=10,
    )

    img = Image.open(io.BytesIO(result)).convert("RGBA")
    img = refine_alpha(img)
    img = trim_and_pad(img, padding)

    alpha = np.array(img.getchannel("A"))
    coverage = np.count_nonzero(alpha > 10) / alpha.size

    return img, coverage


def image_to_png_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


st.set_page_config(page_title="Image Background Remover", layout="wide")

st.title("Image Background Remover")

st.sidebar.header("Settings")

model_name = st.sidebar.selectbox(
    "Pick a model",
    [
        "isnet-general-use",
        "u2net",
        "u2netp",
    ],
)

use_alpha_matting = st.sidebar.checkbox(
    "Use alpha matting — slower, better edges",
    value=False,
)

padding = st.sidebar.slider(
    "Padding",
    min_value=0,
    max_value=120,
    value=PADDING,
    step=10,
)

uploaded_files = st.file_uploader(
    "Upload product images",
    type=["jpg", "jpeg", "png", "webp", "avif"],
    accept_multiple_files=True,
)

if uploaded_files:
    st.info(f"{len(uploaded_files)} image(s) uploaded.")

    if st.button("Process images", use_container_width=True):
        processed_files = []

        progress = st.progress(0)
        status = st.empty()

        total_files = len(uploaded_files)

        for index, uploaded_file in enumerate(uploaded_files, start=1):
            status.info(f"Processing {index} of {total_files}: {uploaded_file.name}")
            st.subheader(uploaded_file.name)

            try:
                original = Image.open(uploaded_file).convert("RGB")
                uploaded_file.seek(0)

                with st.spinner(f"Removing background from {uploaded_file.name}..."):
                    processed, coverage = process_image(
                        uploaded_file,
                        model_name,
                        padding,
                        use_alpha_matting,
                    )

                preview = make_preview(processed)

                col1, col2 = st.columns(2)

                with col1:
                    st.caption("Original")
                    st.image(original, width=350)

                with col2:
                    st.caption(f"Processed preview — coverage: {coverage:.1%}")
                    st.image(preview, width=350)

                png_bytes = image_to_png_bytes(processed)
                output_name = f"{Path(uploaded_file.name).stem}.png"

                processed_files.append((output_name, png_bytes))

                if coverage < 0.30:
                    st.warning("Suspicious low coverage. Check this image manually.")

                st.download_button(
                    "Download PNG",
                    data=png_bytes,
                    file_name=output_name,
                    mime="image/png",
                    key=f"download_{uploaded_file.name}",
                    use_container_width=True,
                )

                st.divider()

            except Exception as e:
                st.error(f"Failed to process {uploaded_file.name}: {e}")

            progress.progress(index / total_files)

        progress.empty()
        status.success("Processing complete")

        if len(processed_files) > 1:
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for filename, png_bytes in processed_files:
                    zip_file.writestr(filename, png_bytes)

            st.subheader("Download All")

            st.download_button(
                "⬇ Download all processed images as ZIP",
                data=zip_buffer.getvalue(),
                file_name="processed_product_images.zip",
                mime="application/zip",
                use_container_width=True,
            )