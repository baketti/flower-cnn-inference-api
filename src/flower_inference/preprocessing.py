"""Pure functions that turn uploaded bytes into the model input tensor."""

from collections.abc import Sequence
from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")


class FileTooLargeError(Exception):
    """The file exceeds the byte limit."""


class UnsupportedFormatError(Exception):
    """The file is not in a supported image format."""


class CorruptImageError(Exception):
    """The file has a supported format but cannot be decoded."""


class TooManyPixelsError(Exception):
    """The image exceeds the pixel limit."""


def decode_image(data: bytes, *, max_bytes: int, max_pixels: int) -> Image.Image:
    """Decode an untrusted image file to RGB.

    The pixel limit is checked on the declared dimensions, before decoding:
    a file of a few kilobytes can expand to hundreds of megapixels.

    EXIF orientation is ignored and transparency is dropped, as in training.
    For files with several frames, only the first one is used.

    Args:
        data: Content of the image file.
        max_bytes: Largest accepted file size, inclusive.
        max_pixels: Largest accepted width times height, inclusive.

    Returns:
        The decoded image, in RGB mode.

    Raises:
        FileTooLargeError: If the file exceeds `max_bytes`.
        UnsupportedFormatError: If the file is not a JPEG, PNG or WebP image,
            or is a 16-bit grayscale PNG.
        TooManyPixelsError: If the image exceeds `max_pixels`.
        CorruptImageError: If the image cannot be decoded.
    """
    if len(data) > max_bytes:
        raise FileTooLargeError(f"file exceeds {max_bytes} bytes")

    try:
        with Image.open(BytesIO(data), formats=ALLOWED_FORMATS) as image:
            if image.width * image.height > max_pixels:
                raise TooManyPixelsError(f"image exceeds {max_pixels} pixels")
            if image.mode.startswith("I;16"):
                # Pillow would clip the values to 255 instead of scaling them.
                raise UnsupportedFormatError("16-bit grayscale is not supported")
            return image.convert("RGB")
    except Image.DecompressionBombError as error:
        raise TooManyPixelsError(f"image exceeds {max_pixels} pixels") from error
    except UnidentifiedImageError as error:
        raise UnsupportedFormatError("not a JPEG, PNG or WebP image") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise CorruptImageError("image cannot be decoded") from error


def to_tensor(
    image: Image.Image,
    *,
    size: tuple[int, int],
    mean: Sequence[float],
    std: Sequence[float],
) -> NDArray[np.float32]:
    """Convert an RGB image to a normalized model input.

    Reproduces the validation preprocessing used in training. Any change here,
    including the interpolation method, silently degrades predictions.

    Args:
        image: Image in RGB mode.
        size: Output height and width. The aspect ratio is not preserved.
        mean: Per-channel mean, for pixel values scaled to [0, 1].
        std: Per-channel standard deviation, on the same scale.

    Returns:
        A contiguous float32 array of shape (1, 3, height, width).
    """
    height, width = size
    resized = image.resize((width, height), Image.Resampling.BILINEAR)

    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (pixels - np.array(mean, dtype=np.float32)) / np.array(
        std, dtype=np.float32
    )
    batch = normalized.transpose(2, 0, 1)[np.newaxis, ...]
    return np.ascontiguousarray(batch, dtype=np.float32)
