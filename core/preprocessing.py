from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from config import MAX_UPLOAD_MB


def prepare_uploaded_image(uploaded_file) -> Image.Image:
    """
    Validate an uploaded image and return a correctly oriented RGB PIL image.

    Ultralytics handles model-specific resizing, letterboxing and normalization
    internally, so those operations are intentionally not duplicated here.
    """
    if uploaded_file is None:
        raise ValueError("Please upload an image.")

    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise ValueError(
            f"Image is {size_mb:.1f} MB. Please upload an image smaller than "
            f"{MAX_UPLOAD_MB} MB."
        )

    try:
        image = Image.open(BytesIO(file_bytes))
        image = ImageOps.exif_transpose(image)
        image.load()
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The uploaded file could not be read as a valid image.") from exc

    if image.width < 32 or image.height < 32:
        raise ValueError("Image dimensions are too small. Please use an image at least 32×32 pixels.")

    return image
