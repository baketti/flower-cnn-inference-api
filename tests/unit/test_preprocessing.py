import struct
import zlib
from io import BytesIO
from typing import Any

import numpy as np
import pytest
from PIL import Image

from flower_inference.preprocessing import (
    CorruptImageError,
    FileTooLargeError,
    TooManyPixelsError,
    UnsupportedFormatError,
    decode_image,
    to_tensor,
)

MAX_BYTES = 1_000_000
MAX_PIXELS = 1_000_000

SIZE = (224, 224)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NO_MEAN = (0.0, 0.0, 0.0)
UNIT_STD = (1.0, 1.0, 1.0)


def encode(image: Image.Image, image_format: str, **options: Any) -> bytes:
    buffer = BytesIO()
    image.save(buffer, image_format, **options)
    return buffer.getvalue()


def decode(data: bytes) -> Image.Image:
    return decode_image(data, max_bytes=MAX_BYTES, max_pixels=MAX_PIXELS)


def noise_image() -> Image.Image:
    pixels = np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def png_chunk(kind: bytes, body: bytes) -> bytes:
    checksum = struct.pack(">I", zlib.crc32(kind + body))
    return struct.pack(">I", len(body)) + kind + body + checksum


def png_with(extra_chunks: bytes, pixel_data: bytes) -> bytes:
    """Build a 4x4 RGB PNG by hand, to control chunks that Pillow would not write."""
    header = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + extra_chunks
        + png_chunk(b"IDAT", pixel_data)
        + png_chunk(b"IEND", b"")
    )


# decode_image: accepted input


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_decode_accepts_supported_formats(image_format: str) -> None:
    image = decode(encode(noise_image(), image_format))

    assert image.mode == "RGB"
    assert image.size == (60, 40)


@pytest.mark.parametrize(
    ("mode", "color", "image_format", "expected"),
    [
        ("L", 100, "PNG", (100, 100, 100)),
        ("LA", (100, 0), "PNG", (100, 100, 100)),
        ("1", 1, "PNG", (255, 255, 255)),
        ("CMYK", (0, 0, 0, 255), "JPEG", (0, 0, 0)),
        # Alpha is dropped, not blended: the hidden color comes back.
        ("RGBA", (200, 10, 30, 0), "PNG", (200, 10, 30)),
    ],
)
def test_decode_converts_other_modes_to_rgb(
    mode: str, color: Any, image_format: str, expected: tuple[int, int, int]
) -> None:
    image = decode(encode(Image.new(mode, (8, 8), color), image_format))

    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == expected


def test_decode_converts_palette_to_rgb() -> None:
    palette_image = Image.new("RGB", (8, 8), (255, 0, 0)).convert("P")

    image = decode(encode(palette_image, "PNG"))

    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("image_format", ["MPO", "WEBP", "PNG"])
def test_decode_uses_first_frame_of_multi_image_files(image_format: str) -> None:
    red = Image.new("RGB", (16, 16), (255, 0, 0))
    blue = Image.new("RGB", (16, 16), (0, 0, 255))
    data = encode(red, image_format, save_all=True, append_images=[blue])

    pixels = np.asarray(decode(data))

    assert pixels[..., 0].min() > 200
    assert pixels[..., 2].max() < 50


def test_decode_ignores_exif_orientation() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees to display

    image = decode(encode(noise_image(), "JPEG", exif=exif))

    assert image.size == (60, 40)


# decode_image: rejected input


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(encode(noise_image(), "GIF"), id="gif"),
        pytest.param(b"not an image", id="text"),
        pytest.param(b"", id="empty"),
    ],
)
def test_decode_rejects_unsupported_formats(data: bytes) -> None:
    with pytest.raises(UnsupportedFormatError):
        decode(data)


def test_decode_rejects_16_bit_grayscale() -> None:
    # Pillow clips these values to 255 instead of scaling them.
    gradient = np.tile(np.linspace(0, 65535, 50).astype(np.uint16), (50, 1))

    with pytest.raises(UnsupportedFormatError):
        decode(encode(Image.fromarray(gradient), "PNG"))


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_decode_rejects_truncated_files(image_format: str) -> None:
    data = encode(noise_image(), image_format)

    with pytest.raises(CorruptImageError):
        decode(data[: len(data) // 2])


def test_decode_rejects_damaged_pixel_data() -> None:
    with pytest.raises(CorruptImageError):
        decode(png_with(b"", b"not a zlib stream"))


def test_decode_rejects_png_metadata_bomb() -> None:
    text = b"key\0\0" + zlib.compress(b"a" * 50_000_000)
    pixel_data = zlib.compress(b"\0" * 4 * (4 * 3 + 1))

    with pytest.raises(CorruptImageError):
        decode(png_with(png_chunk(b"zTXt", text), pixel_data))


def test_decode_byte_limit_is_inclusive() -> None:
    data = encode(noise_image(), "PNG")

    decode_image(data, max_bytes=len(data), max_pixels=MAX_PIXELS)
    with pytest.raises(FileTooLargeError):
        decode_image(data, max_bytes=len(data) - 1, max_pixels=MAX_PIXELS)


def test_decode_pixel_limit_is_inclusive() -> None:
    data = encode(noise_image(), "PNG")

    decode_image(data, max_bytes=MAX_BYTES, max_pixels=60 * 40)
    with pytest.raises(TooManyPixelsError):
        decode_image(data, max_bytes=MAX_BYTES, max_pixels=60 * 40 - 1)


def test_decode_checks_pixels_before_decoding() -> None:
    # Truncated pixel data: decoding it would raise CorruptImageError instead.
    data = encode(noise_image(), "PNG")

    with pytest.raises(TooManyPixelsError):
        decode_image(data[: len(data) // 2], max_bytes=MAX_BYTES, max_pixels=1)


def test_decode_rejects_small_file_with_huge_dimensions() -> None:
    # 200 megapixels: above the threshold where Pillow itself refuses to open.
    data = encode(Image.new("1", (20_000, 10_000)), "PNG")
    assert len(data) < 100_000

    with pytest.raises(TooManyPixelsError):
        decode(data)


# to_tensor


def test_to_tensor_matches_hand_computed_values() -> None:
    image = Image.new("RGB", (300, 200), (255, 0, 51))

    tensor = to_tensor(image, size=SIZE, mean=MEAN, std=STD)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    # (255/255 - 0.485) / 0.229, (0/255 - 0.456) / 0.224, (51/255 - 0.406) / 0.225
    for channel, expected in enumerate([2.2489083, -2.0357143, -0.9155556]):
        np.testing.assert_allclose(tensor[0, channel], expected, rtol=1e-5)


def test_to_tensor_resizes_with_bilinear_interpolation() -> None:
    # Pixel centers fall at 1/4 and 3/4 between black and white.
    # Nearest would give 0, 0, 255, 255; bicubic gives different middle values.
    image = Image.new("RGB", (2, 1))
    image.putpixel((1, 0), (255, 255, 255))

    tensor = to_tensor(image, size=(1, 4), mean=NO_MEAN, std=UNIT_STD)

    np.testing.assert_allclose(tensor[0, 0, 0] * 255, [0, 64, 191, 255], atol=1e-3)


def test_to_tensor_squashes_without_cropping() -> None:
    # A crop to the center square would lose the red and blue edges.
    image = Image.new("RGB", (400, 100), (0, 255, 0))
    image.paste((255, 0, 0), (0, 0, 100, 100))
    image.paste((0, 0, 255), (300, 0, 400, 100))

    tensor = to_tensor(image, size=SIZE, mean=NO_MEAN, std=UNIT_STD)

    np.testing.assert_allclose(tensor[0, :, 112, 0], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(tensor[0, :, 112, 112], [0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(tensor[0, :, 112, 223], [0, 0, 1], atol=1e-6)


@pytest.mark.parametrize("image_size", [(1, 1), (20_000, 1)])
def test_to_tensor_handles_extreme_sizes(image_size: tuple[int, int]) -> None:
    tensor = to_tensor(Image.new("RGB", image_size), size=SIZE, mean=MEAN, std=STD)

    assert tensor.shape == (1, 3, 224, 224)
