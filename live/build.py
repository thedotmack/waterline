"""Build the offline WebGL opening shot. Run with python live/build.py."""

import base64
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from swim.swim import _mask


def wave_texture():
    """Precompute a tileable patch of slopes, curvature and fine crests."""
    size = 256
    frequencies = np.fft.fftfreq(size) * size
    x, y = np.meshgrid(frequencies, frequencies)
    radius = np.hypot(x, y)

    # Periodic Fourier modes tile exactly. Emphasize waves about 28 texels wide.
    rng = np.random.default_rng(330)
    spectrum = np.fft.fft2(rng.normal(size=(size, size)))
    spectrum *= np.exp(-0.5 * ((radius - 9) / 2.9) ** 2)
    spectrum *= (radius >= 5) & (radius <= 22)

    def encode(field):
        values = np.fft.ifft2(field).real
        # The shader decodes 0.5 as zero. Reserve ~3 standard deviations either way.
        scaled = 0.5 + 0.16 * values / values.std()
        return np.clip(scaled * 255 + 0.5, 0, 255).astype(np.uint8)

    channels = [
        encode(1j * spectrum * x),
        encode(1j * spectrum * y),
        encode(spectrum * radius**2),
        encode(spectrum * radius**3 * (radius > 13)),
    ]
    return Image.fromarray(np.stack(channels, axis=-1))


def data_url(image, fmt):
    buffer = BytesIO()
    image.save(buffer, format=fmt, optimize=True, quality=91)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{payload}"


def build():
    with Image.open(ROOT / "sources" / "A.png") as source:
        source = source.convert("RGB")
    if source.size != (1672, 941):
        raise ValueError("The opening shot mask expects a 1672 × 941 source.")

    # Reuse the film's three-channel mask, without loading its C++ renderer.
    channels = _mask(np.asarray(source))
    mask = Image.fromarray(np.moveaxis(channels, 0, -1))
    photo = source.resize((1280, 720), Image.Resampling.LANCZOS)
    mask = mask.resize((836, 471), Image.Resampling.BILINEAR)
    assets = {
        "PHOTO": data_url(photo, "JPEG"),
        "MASK": data_url(mask, "PNG"),
        "WAVES": data_url(wave_texture(), "PNG"),
        "STYLE": (HERE / "style.css").read_text(encoding="utf-8"),
        "SHADER": (HERE / "water.frag").read_text(encoding="utf-8"),
        "PLAYER": (HERE / "player.js").read_text(encoding="utf-8"),
    }
    page = (HERE / "index.html").read_text(encoding="utf-8")
    for key, value in assets.items():
        page = page.replace("{{" + key + "}}", value)
    output = ROOT / "build" / "Waterline-Live.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build())
