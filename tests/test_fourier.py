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


# --------------------------------------------------------------------------- frequencies
N = fourier.N_SAMPLES


def as_points(z):
    return np.column_stack([z.real, z.imag])


def tone(f, n=N, amp=1.0, phase=0.0):
    t = np.arange(n) / n
    return amp * np.exp(1j * (2 * np.pi * f * t + phase))


def test_positive_and_negative_frequencies():
    # anticlockwise at 3 turns, clockwise at 5 turns: coefficients land on +3 and -5
    z = tone(3, amp=0.7, phase=0.4) + tone(-5, amp=0.2, phase=-1.1)
    spec = fourier.transform(as_points(z))
    assert spec.freqs[0] == 3 and spec.freqs[1] == -5
    assert np.isclose(spec.coeffs[0], 0.7 * np.exp(0.4j))  # radius = |c|, start angle = arg c
    assert np.isclose(spec.coeffs[1], 0.2 * np.exp(-1.1j))
    assert np.allclose(fourier.reconstruct(spec, 2), as_points(z), atol=1e-12)
    # between the samples too: z(t) = sum c_k exp(+i 2 pi k t)
    assert np.allclose(fourier.reconstruct(spec, 2, n=1000),
                       as_points(tone(3, 1000, 0.7, 0.4) + tone(-5, 1000, 0.2, -1.1)), atol=1e-12)


def test_frequency_range_and_near_nyquist():
    spec = fourier.transform(as_points(tone(1)))
    assert spec.freqs.min() == -N // 2 and spec.freqs.max() == N // 2 - 1
    assert len(set(spec.freqs.tolist())) == N
    # the highest frequencies, including the Nyquist bin -N/2, survive transform and rebuild
    z = tone(1) + 0.3 * tone(N // 2 - 1) + 0.2 * tone(-(N // 2 - 1)) + 0.1 * tone(-N // 2)
    spec = fourier.transform(as_points(z))
    assert set(spec.freqs[:4].tolist()) == {1, N // 2 - 1, -(N // 2 - 1), -N // 2}
    assert np.allclose(fourier.reconstruct(spec, 4), as_points(z), atol=1e-10)
    # resampled finer (as the GIF/MP4 curve is) the near-Nyquist terms are not aliased
    fine = 2 * N
    expected = tone(1, fine) + 0.3 * tone(N // 2 - 1, fine) + 0.2 * tone(-(N // 2 - 1), fine)
    expected += 0.1 * tone(-N // 2, fine)
    assert np.allclose(fourier.reconstruct(spec, 4, n=fine), as_points(expected), atol=1e-10)


# --------------------------------------------------------------------------- joining parts
def max_step(path):
    return np.hypot(*np.diff(np.vstack([path, path[:1]]), axis=0).T).max()


def test_join_contours_bridges_are_short():
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    b = a + [40, 0]  # 30 apart
    path = outline.join_contours([a, b], spacing=1.0)
    assert path[:, 0].max() == 50 and path[:, 0].min() == 0  # both squares visited
    assert max_step(path) <= 30 + 1e-9  # the only long step is the 30-pixel bridge


def test_separate_strokes_are_not_joined_end_to_start():
    # two horizontal strokes drawn left to right: joining them in order would draw a diagonal
    # from the right end of the first to the left start of the second
    s1 = [[0.1, 0.3], [0.5, 0.3], [0.9, 0.3]]
    s2 = [[0.1, 0.7], [0.5, 0.7], [0.9, 0.7]]
    path = outline.strokes_to_outline([s1, s2])
    assert max_step(path) <= 400 + 1  # the bridge: 0.4 of the 1000-pixel pad, straight down
    on_diagonal = np.array([500.0, -500.0])  # midpoint of (0.9, 0.3) -> (0.1, 0.7), y flipped
    assert np.hypot(*(path - on_diagonal).T).min() > 90


def test_open_stroke_walks_back_and_closed_stroke_does_not():
    t = np.linspace(0, 2 * np.pi, 200)
    loop = np.column_stack([0.5 + 0.3 * np.cos(t), 0.5 + 0.3 * np.sin(t)])
    arc = loop[:100]  # half circle: its ends are far apart
    length = lambda p: np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T).sum()
    assert np.isclose(length(outline.strokes_to_outline([loop])), 2 * np.pi * 300, rtol=0.02)
    # no 600-pixel chord across the half circle: there and back along the arc instead
    assert np.isclose(length(outline.strokes_to_outline([arc])), 2 * np.pi * 300, rtol=0.02)
    assert max_step(outline.strokes_to_outline([arc])) < 5


def test_drawing_of_dots_is_refused():
    with pytest.raises(ValueError):
        outline.strokes_to_outline([[[0.5, 0.5], [0.5002, 0.5]]])


# --------------------------------------------------------------------------- degenerate outlines
def test_too_few_or_repeated_points_are_refused():
    with pytest.raises(ValueError):
        fourier.prepare(np.array([[0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(ValueError):
        fourier.prepare(np.ones((10, 2)))


def test_tiny_outline_is_scaled_up():
    big = fourier.prepare(shapes.star())
    tiny = fourier.prepare(shapes.star() * 1e-6 + 3)
    assert np.allclose(tiny, big, atol=1e-6)


def test_flat_outline_gives_finite_measures():
    line = np.column_stack([np.linspace(0, 1, 50), np.zeros(50)])  # walked there, closed straight back
    spec = fourier.transform(fourier.prepare(line))
    acc = fourier.accuracy(spec, 10)
    assert all(np.isfinite(v) for v in acc.values())


# --------------------------------------------------------------------------- IoU
def test_iou_depends_on_raster_resolution():
    # a circle against one 1 % smaller: the true IoU is 0.99^2 = 98.01 %
    target = as_points(tone(1) * 0.9)
    spec = fourier.Spectrum(coeffs=np.array([0.9 * 0.99]), freqs=np.array([1]), target=target)
    fine = fourier.accuracy(spec, 1, iou_raster=2000)["iou"]
    coarse = [fourier.accuracy(spec, 1, iou_raster=r)["iou"] for r in (10, 15, 20, 25, 30, 40)]
    assert abs(fine - 98.01) < 0.2
    assert max(coarse) - min(coarse) > 3  # coarse grids scatter widely around the true value
    assert max(coarse) == 100.0  # ... and some miss the difference entirely
    # and with many circles the error falls below a coarse pixel and is missed altogether
    star = fourier.transform(fourier.prepare(shapes.star()))
    assert fourier.accuracy(star, 100, iou_raster=25)["iou"] == 100.0
    assert fourier.accuracy(star, 100, iou_raster=1600)["iou"] < 100.0


# --------------------------------------------------------------------------- uploads
def png(img):
    import cv2
    ok, data = cv2.imencode(".png", img)
    assert ok
    return data.tobytes()


def test_16bit_grayscale_upload():
    import cv2
    img = np.full((200, 200), 60000, np.uint16)
    cv2.circle(img, (100, 100), 60, 2000, -1)
    gray = outline.load_gray(png(img))
    assert gray.dtype == np.uint8 and gray.max() >= 230 and gray.min() <= 10
    for threshold in (None, 128):  # automatic and manual threshold both find the disc
        mask, _ = outline.silhouette_mask(gray, threshold, False)
        assert 0.25 < (mask > 0).mean() < 0.31  # pi * 60^2 / 200^2 = 0.28
    assert outline.edge_mask(gray, 50, 150).any()


def test_16bit_colour_with_transparency():
    img = np.zeros((100, 100, 4), np.uint16)
    img[:, :, 3] = 0  # fully transparent: should count as white
    img[30:70, 30:70] = [0, 0, 0, 65535]  # opaque black square
    gray = outline.load_gray(png(img))
    assert gray[0, 0] == 255 and gray[50, 50] == 0


def test_upload_limits():
    with pytest.raises(ValueError, match="MB"):
        outline.check_image_size(b"\0" * (outline.MAX_UPLOAD_MB * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="pixels"):
        outline.load_gray(png(np.zeros((4, outline.MAX_SIDE + 1), np.uint8)))
    with pytest.raises(ValueError):
        outline.load_gray(b"not an image")


# --------------------------------------------------------------------------- export length
@pytest.mark.parametrize("seconds,stages", [(8, None), (20, [1, 3, 5, 10]), (2, list(range(1, 20)))])
def test_gif_duration_is_what_is_reported(seconds, stages):
    from PIL import Image
    import io
    from epicycles import gif_export
    spec = fourier.transform(fourier.prepare(shapes.heart()))
    k = 20 if stages else 10
    data = render_gif(spec.coeffs, spec.freqs, spec.target, k, size=60, seconds=seconds, stages=stages)
    im = Image.open(io.BytesIO(data))
    played = 0
    for i in range(im.n_frames):
        im.seek(i)
        played += im.info["duration"]
    n = len(gif_stages(k, stages))
    timing = gif_export.gif_timing(seconds, n)
    assert played == round(1000 * timing.total)
    assert np.isclose(timing.pauses, gif_export.STAGE_PAUSE * (n - 1) + gif_export.FINAL_PAUSE)
    if seconds * gif_export.FPS / n >= gif_export.MIN_STAGE_FRAMES:
        assert np.isclose(timing.drawing, seconds)  # the chosen time is the drawing time
    else:
        assert timing.drawing > seconds  # too short for that many stages: reported as longer


@pytest.mark.parametrize("seconds,stages", [(3, None), (4, [1, 3, 5])])
def test_mp4_duration_is_what_is_reported(seconds, stages, tmp_path):
    import imageio_ffmpeg
    from epicycles import gif_export
    spec = fourier.transform(fourier.prepare(shapes.heart()))
    k = 10
    data = render_mp4(spec.coeffs, spec.freqs, spec.target, k, size=64, seconds=seconds, stages=stages)
    path = tmp_path / "out.mp4"
    path.write_bytes(data)
    n_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    timing = gif_export.video_timing(seconds, len(gif_stages(k, stages)))
    assert np.isclose(timing.drawing, seconds)
    assert n_frames == round(timing.total * gif_export.VIDEO_FPS)


# --------------------------------------------------------------------------- circles switched off
def test_switching_a_frequency_off_removes_exactly_that_term():
    z = tone(3, amp=0.7) + tone(-5, amp=0.2) + tone(1, amp=0.1)
    spec = fourier.transform(as_points(z))
    off = fourier.switch_off(spec, [-5])
    assert np.array_equal(off.freqs, spec.freqs)  # every circle keeps its place in the chain
    assert off.coeffs[1] == 0 and np.allclose(off.coeffs[[0, 2]], spec.coeffs[[0, 2]])
    assert np.allclose(fourier.reconstruct(off, 3), as_points(tone(3, amp=0.7) + tone(1, amp=0.1)))
    assert fourier.switch_off(spec, []) is spec


def test_switched_off_circles_in_the_measures():
    spec = fourier.transform(fourier.prepare(shapes.heart()))
    k = 30
    biggest, outside = int(spec.freqs[0]), int(spec.freqs[k + 5])
    on, off = fourier.accuracy(spec, k), fourier.accuracy(spec, k, off=[biggest])
    assert off["mean_dev"] > on["mean_dev"] and off["iou"] < on["iou"]
    power = np.abs(spec.coeffs) ** 2
    lost = 100 * power[0] / power[spec.freqs != 0].sum()
    assert np.isclose(on["energy"] - off["energy"], lost)
    assert fourier.accuracy(spec, k, off=[outside]) == on  # not among the k in use: no change


# --------------------------------------------------------------------------- SVG upload
from epicycles import svg  # noqa: E402


def svg_doc(body: str, attrs: str = 'viewBox="0 0 100 100"') -> bytes:
    return f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}>{body}</svg>'.encode()


def test_svg_path_commands_absolute_and_relative():
    a = svg.parse_path("M10 10 L20 10 H30 V20 Z")
    b = svg.parse_path("m10 10 l10 0 h10 v10 z")
    assert len(a) == len(b) == 1 and a[0][1] and b[0][1]
    assert np.allclose(a[0][0], b[0][0])
    assert np.allclose(a[0][0][-1], [30, 20])
    # implicit line-tos after a move-to, and compact numbers
    (p, closed), = svg.parse_path("M0,0 10,0 10-10.5e0")
    assert not closed and np.allclose(p, [[0, 0], [10, 0], [10, -10.5]])


def test_svg_curves_follow_exact_geometry():
    # two arcs make a circle of radius 10 round (10, 0)
    (p, _), = svg.parse_path("M0 0 A10 10 0 0 1 20 0 A10 10 0 0 1 0 0 Z")
    assert np.allclose(np.hypot(p[:, 0] - 10, p[:, 1]), 10)
    # compact arc flags ("0 01" written "001") parse the same
    (q, _), = svg.parse_path("M0 0a10 10 0 0120 0")
    assert np.allclose(q[-1], [20, 0]) and q[:, 1].min() < -9.9  # sweep 1 goes through y = -10
    # cubic: ends exactly at its end point; quadratic midpoint is the textbook value
    (c, _), = svg.parse_path("M0 0 C0 10 10 10 10 0")
    assert np.allclose(c[-1], [10, 0]) and np.isclose(c[:, 1].max(), 7.5, atol=0.01)
    (qd, _), = svg.parse_path("M0 0 Q5 10 10 0")
    assert np.isclose(qd[:, 1].max(), 5.0, atol=0.01)
    # S reflects the previous control point: a symmetric S-curve
    (s, _), = svg.parse_path("M0 0 C0 10 10 10 10 0 S20 -10 20 0")
    assert np.isclose(s[:, 1].min(), -7.5, atol=0.01)


def test_svg_shapes_and_transforms():
    doc = svg_doc('<g transform="translate(50 0)"><rect x="0" y="0" width="10" height="20" '
                  'transform="scale(2)"/></g><circle cx="0" cy="0" r="5" transform="rotate(90 10 0)"/>')
    shapes = svg.read_svg(doc)
    rect = shapes[0][0][0][0]
    assert np.allclose(rect.min(axis=0), [50, 0]) and np.allclose(rect.max(axis=0), [70, 40])
    circle_pts = shapes[1][0][0][0]
    assert np.allclose(circle_pts.mean(axis=0), [10, -10], atol=1e-9)  # (0,0) turned 90° round (10,0)
    assert np.allclose(np.hypot(*(circle_pts - [10, -10]).T), 5)


def test_svg_hidden_transparent_and_white_shapes():
    doc = svg_doc('<rect width="100" height="100" fill="#ffffff00"/>'  # transparent background
                  '<rect width="100" height="100" fill="white"/>'  # white page
                  '<rect x="5" y="5" width="9" height="9" style="display:none"/>'
                  '<defs><circle r="40"/></defs>'
                  '<g fill="none" stroke="black"><path d="M0 0 L50 50"/></g>'
                  '<circle cx="50" cy="50" r="20" fill="#123456"/>')
    shapes = svg.read_svg(doc)
    assert [(f, s) for _, f, s in shapes] == [(False, True), (True, False)]  # the line, the circle
    raw, _ = svg.svg_outline(doc, "fill")  # just the circle
    spec = fourier.transform(fourier.prepare(raw))
    assert abs(spec.freqs[0]) == 1 and fourier.accuracy(spec, 1)["iou"] > 98


def test_svg_fill_merges_overlaps_and_paths_keep_lines():
    doc = svg_doc('<rect x="10" y="10" width="40" height="40"/><rect x="30" y="30" width="40" height="40"/>')
    raw, preview = svg.svg_outline(doc, "fill")
    pts = fourier.prepare(raw)
    assert preview.shape == (600, 600, 3)
    # the union is one L-free octagon-like outline: 8 corners, no bridges needed
    assert len(fourier.transform(pts).coeffs) == fourier.N_SAMPLES
    lines = svg_doc('<g fill="none" stroke="black"><path d="M10 10 L90 10"/><path d="M10 50 L90 50"/></g>')
    with pytest.raises(ValueError, match="Paths as drawn"):
        svg.svg_outline(lines, "fill")
    raw, _ = svg.svg_outline(lines, "paths")
    steps = np.hypot(*np.diff(np.vstack([raw, raw[:1]]), axis=0).T)
    gap = raw[:, 1].max() - raw[:, 1].min()
    assert steps.max() <= gap + 1e-6  # the straight bridge down, not a diagonal from end to start


def test_svg_matches_circle_precisely():
    doc = svg_doc('<circle cx="50" cy="50" r="40"/>')
    for mode in ("fill", "paths"):
        raw, _ = svg.svg_outline(doc, mode)
        spec = fourier.transform(fourier.prepare(raw))
        assert abs(spec.freqs[0]) == 1  # SVG's y points down, so its circles turn the other way
        assert fourier.accuracy(spec, 1)["mean_dev"] < (0.05 if mode == "paths" else 0.2)


def test_svg_refuses_bad_files():
    with pytest.raises(ValueError):
        svg.read_svg(b"<svg><path d='M0 0 L")
    with pytest.raises(ValueError, match="entity"):
        svg.read_svg(b'<!DOCTYPE svg [<!ENTITY a "aaaa">]><svg>&a;</svg>')
    with pytest.raises(ValueError, match="No shapes"):
        svg.read_svg(svg_doc("<text>hello</text>"))
    with pytest.raises(ValueError, match="MB"):
        svg.read_svg(b" " * (outline.MAX_UPLOAD_MB * 1024 * 1024 + 1))


# --------------------------------------------------------------------------- GeoJSON upload
from epicycles import geojson  # noqa: E402
import json  # noqa: E402


def geo(obj) -> bytes:
    return json.dumps(obj).encode()


def square(lon0, lat0, size=1.0):
    return [[lon0, lat0], [lon0 + size, lat0], [lon0 + size, lat0 + size], [lon0, lat0 + size], [lon0, lat0]]


def test_geojson_feature_collection_and_kinds():
    data = geo({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [square(10, 50)]}},
        {"type": "Feature", "properties": {}, "geometry": {
            "type": "MultiPolygon", "coordinates": [[square(13, 50)], [square(16, 50, 0.5)]]}},
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0, 0]}},  # ignored
        {"type": "Feature", "geometry": {"type": "GeometryCollection", "geometries": [
            {"type": "LineString", "coordinates": [[10, 52], [12, 53, 100]]}]}},  # height dropped
    ]})
    shapes = geojson.read_geojson(data)
    assert [(f, s) for _, f, s in shapes] == [(True, False)] * 3 + [(False, True)]
    raw, _ = svg.shapes_outline(shapes, "fill")  # three islands joined into one closed outline
    raw_paths, _ = svg.shapes_outline(shapes, "paths")
    assert np.isfinite(fourier.prepare(raw)).all() and np.isfinite(fourier.prepare(raw_paths)).all()


def test_geojson_projection_is_equal_area_and_north_up():
    # a 1° square at 60° N is half as wide as it is tall (cos 60° = 0.5), and north is at the top
    (subs, _, _), = geojson.read_geojson(geo({"type": "Polygon", "coordinates": [square(10, 60)]}))
    p = subs[0][0]
    width, height = np.ptp(p[:, 0]), np.ptp(p[:, 1])
    assert np.isclose(width / height, np.cos(np.radians(60.5)), atol=0.01)
    north = p[np.argmax([lat for _, lat in square(10, 60)])]
    assert north[1] == p[:, 1].min()  # y points down, as in SVG, so north has the smallest y


def test_geojson_across_the_date_line_stays_together():
    obj = {"type": "MultiPolygon", "coordinates": [[square(178, -17)], [square(-179.5, -17)]]}
    shapes = geojson.read_geojson(geo(obj))
    xs = np.concatenate([p[:, 0] for subs, _, _ in shapes for p, _ in subs])
    assert np.ptp(xs) < 5  # about 3° wide, not 358°


def test_geojson_real_country_matches_builtin():
    rings = json.loads((Path(__file__).resolve().parents[1] / "data/countries/denmark.json").read_text())["rings"]
    obj = {"type": "MultiPolygon", "coordinates": [[r] for r in rings.values()]}
    raw, _ = svg.shapes_outline(geojson.read_geojson(geo(obj)), "fill")
    mine = fourier.transform(fourier.prepare(raw))
    builtin = fourier.transform(fourier.prepare(shapes.ALL["Denmark"]()))
    # same projection and shape: the largest circles agree in size
    assert np.allclose(np.abs(mine.coeffs[:3]), np.abs(builtin.coeffs[:3]), rtol=0.05)


def test_geojson_refuses_bad_files():
    with pytest.raises(ValueError, match="Could not read"):
        geojson.read_geojson(b"{not json")
    with pytest.raises(ValueError, match="points are not drawn"):
        geojson.read_geojson(geo({"type": "Point", "coordinates": [1, 2]}))
    with pytest.raises(ValueError, match="Bad coordinates"):
        geojson.read_geojson(geo({"type": "Polygon", "coordinates": [[1, 2, 3]]}))


# --------------------------------------------------------------------------- one continuous line
from epicycles import one_line  # noqa: E402


def drawing_of(*draw) -> np.ndarray:
    """A white 300 x 300 picture with black lines 4 pixels thick."""
    import cv2
    img = np.full((300, 300), 255, np.uint8)
    for f in draw:
        f(img)
    return img


def test_one_line_traces_the_middle_of_drawn_lines_once():
    import cv2
    img = drawing_of(lambda im: cv2.line(im, (40, 100), (260, 100), 0, 4),
                     lambda im: cv2.line(im, (40, 200), (260, 200), 0, 4))
    res = one_line.one_line(img, 5)
    assert res.kind == "line art" and len(res.strokes) == 2
    for s in res.strokes:  # each line once, along its middle (not its two edges)
        assert np.ptp(s[:, 1]) < 3 and min(abs(s[:, 1].mean() - 100), abs(s[:, 1].mean() - 200)) < 1.5
    assert 400 < res.drawn < 460  # two lines of about 220 pixels
    # the pen jumps straight down between the near ends: 100 there, 100 back, never diagonally
    assert res.travel < 2 * 100 + 10


def test_one_line_edges_of_a_photo():
    import cv2
    rng = np.random.default_rng(0)
    img = (120 + 60 * np.mgrid[0:400, 0:500][1] / 500).astype(np.float32)  # shaded background
    cv2.circle(img, (180, 200), 90, 40, -1)
    cv2.rectangle(img, (300, 120), (440, 300), 220, -1)
    img = np.clip(cv2.GaussianBlur(img, (0, 0), 2) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    res = one_line.one_line(img, 5)
    assert res.kind == "photo" and len(res.strokes) == 2  # the circle and the rectangle, nothing else
    assert abs(res.drawn - (2 * np.pi * 90 + 2 * (140 + 180))) < 40


def test_one_line_order_keeps_jumps_short():
    # ten short strokes on a line, shuffled and some reversed: the best tour is about 2 x 900
    rng = np.random.default_rng(1)
    strokes = [np.array([[100.0 * i, 0.0], [100.0 * i + 50, 0.0]]) for i in range(10)]
    shuffled = [s[::-1] if rng.random() < 0.5 else s for s in (strokes[i] for i in rng.permutation(10))]
    tour = one_line.order_strokes(shuffled)
    travel = sum(np.hypot(*(b[0] - a[-1])) for a, b in zip(tour, tour[1:] + tour[:1]))
    assert travel <= 2 * 950 + 1e-6
    assert sorted(round(s[:, 0].min()) for s in tour) == [100 * i for i in range(10)]  # all strokes kept


def test_one_line_detail_adds_strokes_and_blank_picture_is_refused():
    gray = outline.load_gray((Path(__file__).resolve().parents[1] / "source_images/geology.jpeg").read_bytes()) \
        if (Path(__file__).resolve().parents[1] / "source_images/geology.jpeg").exists() else None
    if gray is not None:  # source pictures are not in the repository
        low, high = one_line.one_line(gray, 2), one_line.one_line(gray, 9)
        assert len(high.strokes) > len(low.strokes)
    with pytest.raises(ValueError, match="No clear edges"):
        one_line.one_line(np.full((200, 200), 200, np.uint8), 5)


def test_one_line_outline_feeds_the_transform():
    import cv2
    img = drawing_of(lambda im: cv2.circle(im, (150, 150), 80, 0, 3),
                     lambda im: cv2.line(im, (60, 270), (240, 270), 0, 3))
    raw, res = one_line.outline(img, 5)
    pts = fourier.prepare(raw)
    assert pts.shape == (fourier.N_SAMPLES, 2) and np.isfinite(pts).all()
    assert raw[:, 1].max() <= 0  # y flipped to point up
    assert one_line.preview(img, res).shape == (300, 300, 3)


# --------------------------------------------------------------------------- Christmas season
@pytest.mark.parametrize("when, expected", [
    ("2026-11-30T22:59:00+00:00", False),  # 23:59 on 30 Nov in Denmark
    ("2026-11-30T23:00:00+00:00", True),   # midnight 1 Dec in Denmark (still 30 Nov in UTC)
    ("2026-12-20T12:00:00+00:00", True),
    ("2027-01-06T22:59:00+00:00", True),   # 23:59 on 6 Jan in Denmark
    ("2027-01-06T23:00:00+00:00", False),  # 7 Jan in Denmark
    ("2026-07-01T12:00:00+00:00", False),
])
def test_christmas_season_follows_danish_time(when, expected):
    from datetime import datetime

    from epicycles.season import is_christmas_season

    assert is_christmas_season(datetime.fromisoformat(when)) is expected


# --------------------------------------------------------------------------- separate X and Y
from epicycles import xy  # noqa: E402


def test_xy_series_draws_the_same_curve_as_all_frequencies_up_to_n():
    points = fourier.prepare(shapes.heart())
    spec, series = fourier.transform(points), xy.transform(points)
    for n in (1, 7, 100):
        used = np.abs(spec.freqs) <= n
        single = fourier.Spectrum(np.where(used, spec.coeffs, 0), spec.freqs, points)
        assert np.allclose(xy.curve(series, n, len(points)), fourier.reconstruct(single, len(points)))


def test_xy_coefficients_match_the_formula():
    t = np.arange(512) / 512
    points = np.column_stack([0.3 + 0.5 * np.cos(2 * np.pi * t) + 0.2 * np.sin(2 * np.pi * 3 * t),
                              -0.1 + 0.4 * np.sin(2 * np.pi * 2 * t)])
    s = xy.transform(points)
    assert np.allclose(s.centre, (0.3, -0.1))
    assert np.allclose(s.x[:3], [0.5, 0, -0.2j]) and np.allclose(s.y[:3], [0, -0.4j, 0])
    assert np.allclose(xy.curve(s, 3, 512), points)


def test_xy_chain_tips_give_the_pen_and_stay_clear_of_the_figure():
    points = fourier.prepare(shapes.ALL["Norway"]())
    s = xy.transform(points)
    place = xy.layout(s)
    left, right, bottom, top = place["box"]
    curve = xy.curve(s, 40, 4096)
    for i in range(0, 4096, 256):
        tops, lefts = xy.chains(s, 40, i / 4096, place)
        assert np.allclose([tops[-1].real, lefts[-1].imag], curve[i])
        assert tops.imag.min() > points[:, 1].max() and lefts.real.max() < points[:, 0].min()
        joints = np.concatenate([tops, lefts])
        assert left <= joints.real.min() and joints.real.max() <= right
        assert bottom <= joints.imag.min() and joints.imag.max() <= top


def test_xy_accuracy_and_switching_off():
    s = xy.transform(fourier.prepare(shapes.heart()))
    few, many = xy.accuracy(s, 3), xy.accuracy(s, 100)
    assert many["mean_dev"] < few["mean_dev"] and many["energy"] > few["energy"]
    assert xy.accuracy(s, 3, off=[("y", 9)]) == few  # not in use: no change
    off = xy.switch_off(s, [("x", 1)])
    assert off.x[0] == 0 and s.x[0] != 0 and np.array_equal(off.y, s.y)
    assert xy.accuracy(s, 3, off=[("x", 1)])["energy"] < few["energy"]


def test_xy_exports():
    s = xy.transform(fourier.prepare(shapes.heart()))
    assert render_gif(None, None, s.target, 5, size=120, seconds=1, stages=[1], xy=s)[:3] == b"GIF"
    assert render_mp4(None, None, s.target, 5, size=120, seconds=1, xy=s)[4:8] == b"ftyp"
