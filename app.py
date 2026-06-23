import gc
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from rembg import remove, new_session


PADDING = 40
MIN_OBJECT_AREA = 500
ALPHA_THRESHOLD = 12
EDGE_BLUR = 1.2
MODEL_NAME = "isnet-general-use"

# Cloud safety: very large images can crash Streamlit Cloud.
MAX_INPUT_DIMENSION = 1800
MAX_OUTPUT_DIMENSION = 2200


@st.cache_resource
def load_session(model_name: str):
    return new_session(model_name)


def resize_for_processing(img: Image.Image, max_dimension: int) -> Image.Image:
    img = ImageOps.exif_transpose(img)

    width, height = img.size
    largest_side = max(width, height)

    if largest_side <= max_dimension:
        return img

    scale = max_dimension / largest_side
    new_size = (
        int(width * scale),
        int(height * scale),
    )

    return img.resize(new_size, Image.LANCZOS)


def image_to_input_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()

    # JPEG is smaller/faster for rembg input than PNG.
    rgb = img.convert("RGB")
    rgb.save(buffer, format="JPEG", quality=95, optimize=True)

    return buffer.getvalue()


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

    width, height = img.size
    canvas = Image.new(
        "RGBA",
        (width + padding * 2, height + padding * 2),
        (255, 255, 255, 0),
    )
    canvas.paste(img, (padding, padding), img)

    return canvas


def limit_output_size(img: Image.Image, max_dimension: int) -> Image.Image:
    width, height = img.size
    largest_side = max(width, height)

    if largest_side <= max_dimension:
        return img

    scale = max_dimension / largest_side
    new_size = (
        int(width * scale),
        int(height * scale),
    )

    return img.resize(new_size, Image.LANCZOS)


def make_preview(img: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def process_image(
    uploaded_file,
    model_name: str,
    padding: int,
    use_alpha_matting: bool,
):
    session = load_session(model_name)

    source_img = Image.open(uploaded_file).convert("RGB")
    source_img = resize_for_processing(source_img, MAX_INPUT_DIMENSION)

    input_bytes = image_to_input_bytes(source_img)

    result = remove(
        input_bytes,
        session=session,
        alpha_matting=use_alpha_matting,
        alpha_matting_foreground_threshold=240,
        alpha_matting_background_threshold=10,
        alpha_matting_erode_size=10,
    )

    img = Image.open(io.BytesIO(result)).convert("RGBA")
    img = refine_alpha(img)
    img = trim_and_pad(img, padding)
    img = limit_output_size(img, MAX_OUTPUT_DIMENSION)

    alpha = np.array(img.getchannel("A"))
    coverage = np.count_nonzero(alpha > 10) / alpha.size

    return img, coverage, source_img.size


def image_to_png_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


st.set_page_config(page_title="Image Background Remover", layout="wide")

st.title("Image Background Remover")

st.sidebar.header("Settings")

st.sidebar.caption(f"Model: {MODEL_NAME}")

use_alpha_matting = st.sidebar.checkbox(
    "Use alpha matting — slower, higher memory",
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

    if len(uploaded_files) > 5:
        st.warning(
            "For Streamlit Cloud stability, process 1–5 images at a time. "
            "Large batches are more likely to run out of memory."
        )

    if st.button("Process images", use_container_width=True):
        processed_files = []

        progress = st.progress(0)
        status = st.empty()

        total_files = len(uploaded_files)

        for index, uploaded_file in enumerate(uploaded_files, start=1):
            status.info(f"Processing {index} of {total_files}: {uploaded_file.name}")
            st.subheader(uploaded_file.name)

            original = None
            processed = None
            preview = None
            png_bytes = None

            try:
                original = Image.open(uploaded_file).convert("RGB")
                original = ImageOps.exif_transpose(original)
                original_preview = resize_for_processing(original, 900)

                uploaded_file.seek(0)

                with st.spinner(f"Removing background from {uploaded_file.name}..."):
                    processed, coverage, processing_size = process_image(
                        uploaded_file,
                        MODEL_NAME,
                        padding,
                        use_alpha_matting,
                    )

                preview = make_preview(processed)

                col1, col2 = st.columns(2)

                with col1:
                    st.caption("Original preview")
                    st.image(original_preview, width=350)
                    st.caption(f"Processing size: {processing_size[0]} × {processing_size[1]} px")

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
                    key=f"download_{uploaded_file.name}_{index}",
                    use_container_width=True,
                )

                st.divider()

            except Exception as e:
                st.error(f"Failed to process {uploaded_file.name}: {e}")

            finally:
                del original
                del processed
                del preview
                del png_bytes
                gc.collect()

            progress.progress(index / total_files)

        progress.empty()
        status.success("Processing complete")

        if len(processed_files) > 1:
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for filename, file_bytes in processed_files:
                    zip_file.writestr(filename, file_bytes)

            st.subheader("Download All")

            st.download_button(
                "⬇ Download all processed images as ZIP",
                data=zip_buffer.getvalue(),
                file_name="processed_product_images.zip",
                mime="application/zip",
                use_container_width=True,
            )