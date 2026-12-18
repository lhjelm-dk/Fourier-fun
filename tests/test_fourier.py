import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epicycles import fourier, outline, shapes  # noqa: E402
from epicycles.gif_export import gif_stages, render_gif, render_mp4  # noqa: E402


def circle(n=300, r=2.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def test_circle_needs_one_epicycle():
    spec = fourier.transform(fourier.prepare(circle()))
    assert spec.freqs[0] == 1
    acc = fourier.accuracy(spec, 1)
    assert acc["mean_dev"] < 0.1 and acc["energy"] > 99.9 and acc["iou"] > 99


def test_full_spectrum_is_exact():
    pts = fourier.prepare(shapes.star())
    spec = fourier.transform(pts)
    assert np.allclose(fourier.reconstruct(spec, fourier.N_SAMPLES), pts, atol=1e-9)
    assert np.allclose(fourier.reconstruct(spec, 40, n=fourier.N_SAMPLES),
                       fourier.reconstruct(spec, 40), atol=1e-9)


def test_accuracy_improves_with_more_circles():
    spec = fourier.transform(fourier.prepare(shapes.star()))
    a5, a50 = fourier.accuracy(spec, 5), fourier.accuracy(spec, 50)
    assert a50["mean_dev"] < a5["mean_dev"]
    assert a50["energy"] > a5["energy"]


def test_prepare_normalises():
    pts = fourier.prepare(circle(r=37) + 100)
    assert len(pts) == fourier.N_SAMPLES
    assert np.allclose(pts.mean(axis=0), 0, atol=1e-9)
    assert np.isclose(np.abs(pts).max(), 1)


@pytest.mark.parametrize("name", list(shapes.ALL))
def test_every_preset_builds(name):
    pts = fourier.prepare(shapes.ALL[name]())
    assert pts.shape == (fourier.N_SAMPLES, 2) and np.isfinite(pts).all()


def test_join_contours_makes_one_closed_path():
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
    b = a + 30
    path = outline.join_contours([a, b])
    assert len(path) > 8


def test_silhouette_from_image_bytes():
    import cv2
    img = np.full((200, 200), 255, np.uint8)
    cv2.circle(img, (100, 100), 60, 0, -1)
    ok, png = cv2.imencode(".png", img)
    gray = outline.load_gray(png.tobytes())
    mask, _ = outline.silhouette_mask(gray, None, False)
    pts = outline.largest_outline(mask)
    spec = fourier.transform(fourier.prepare(pts))
    assert fourier.accuracy(spec, 3)["iou"] > 97


def test_gif_renders():
    spec = fourier.transform(fourier.prepare(shapes.heart()))
    data = render_gif(spec.coeffs, spec.freqs, spec.target, 10, frames=6, size=200)
    assert data[:6] in (b"GIF87a", b"GIF89a")


def test_progressive_gif():
    from PIL import Image
    import io
    spec = fourier.transform(fourier.prepare(shapes.ALL["Heart"]()))
    assert gif_stages(20, [500, 1, 5, 20, 5]) == [1, 5, 20]
    data = render_gif(spec.coeffs, spec.freqs, spec.target, 20, frames=4, size=120, stages=[1, 5])
    im = Image.open(io.BytesIO(data))
    assert im.n_frames == 3 * 5  # three stages of 4 frames plus the finished drawing


def test_mp4_renders():
    spec = fourier.transform(fourier.prepare(shapes.ALL["Heart"]()))
    data = render_mp4(spec.coeffs, spec.freqs, spec.target, 10, size=120, seconds=1, stages=[2])
    assert data[4:8] == b"ftyp"
