"""Fourier epicycle drawing: chained spinning circles that redraw a figure.

Run with:  .venv\\Scripts\\streamlit run app.py   (or .\\run.ps1)
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

from epicycles import fourier, geojson, one_line, outline, shapes, svg, xy
from epicycles.season import is_christmas_season
from epicycles.components import drawing_pad, epicycle_canvas
from epicycles.gif_export import gif_stages, gif_timing, render_gif, render_mp4, video_timing

st.set_page_config(page_title="Fourier epicycle drawing", page_icon=":material/all_inclusive:", layout="wide")
st.html("""<style>
/* tabs as filled buttons: dark grey, gold when selected */
.stTabs [role="tablist"] { gap: 6px; }
.stTabs [data-testid="stTab"] { background: #1f1f26; border-radius: 8px 8px 0 0; padding: 6px 14px; }
.stTabs [data-testid="stTab"]:hover { background: #2c2c36; }
.stTabs [data-testid="stTab"][aria-selected="true"] { background: #ffd166; }
.stTabs [data-testid="stTab"][aria-selected="true"] p { color: #0b0b0d; font-weight: 600; }
.stTabs .react-aria-SelectionIndicator { display: none; }
</style>""")

TABLE_KS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
GIF_STAGE_OPTIONS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750,
                     1000, 1500, 2000)  # circle counts offered for progressive GIF/MP4 stages
GIF_STAGE_DEFAULT = (1, 3, 5, 10, 20, 100, 500)
# slider stops: every value up to 30, then coarser steps up to 2000
K_OPTIONS = (list(range(1, 31)) + list(range(35, 101, 5)) + list(range(110, 301, 10))
             + list(range(325, 1001, 25)) + list(range(1050, 2001, 50)))
# the Christmas source is only offered from 1 December to 6 January (Danish time)
SOURCES = ["Figures", "Christmas", "Upload", "Draw"] if is_christmas_season() else ["Figures", "Upload", "Draw"]
SOURCE_ICONS = {
    "Figures": ":material/category:",
    "Christmas": ":material/park:",
    "Upload": ":material/upload:",
    "Draw": ":material/draw:",
}


# --------------------------------------------------------------------------- cached work
@st.cache_data(show_spinner=False)
def preset_points(name: str) -> np.ndarray:
    return fourier.prepare(shapes.ALL[name]())


@st.cache_data(show_spinner=False, max_entries=20)
def vector_points(data: bytes, kind: str, mode: str, smoothing: float) -> tuple[np.ndarray, np.ndarray]:
    """Outline from an SVG or GeoJSON file (kind "svg" or "geojson")."""
    found = svg.read_svg(data) if kind == "svg" else geojson.read_geojson(data)
    raw, preview = svg.shapes_outline(found, "fill" if mode == "Filled shape" else "paths")
    return fourier.prepare(raw, smoothing), preview


@st.cache_data(show_spinner=False, max_entries=20)
def upload_points(data: bytes, mode: str, threshold: int | None, invert: bool, low: int, high: int,
                  smoothing: float, detail: int = 5) -> tuple[np.ndarray, np.ndarray, str]:
    """Outline, preview and a short note for the preview caption."""
    gray = outline.load_gray(data)
    note = ""
    if mode == "Silhouette":
        mask, used = outline.silhouette_mask(gray, threshold, invert)
        raw = outline.largest_outline(mask)
        note = f" (threshold {used})"
    elif mode == "Edges":
        raw = outline.edges_to_outline(outline.edge_mask(gray, low, high))
    else:
        raw, res = one_line.outline(gray, detail)
        share = 100 * res.travel / (res.drawn + res.travel)
        note = (f": {len(res.strokes)} strokes ({'centre lines of a drawing' if res.kind == 'line art' else 'edges of a photo'})"
                f". Red: the pen's jumps between strokes, {share:.0f} % of the line")
        return fourier.prepare(raw, smoothing), one_line.preview(gray, res), note
    return fourier.prepare(raw, smoothing), outline.outline_preview(gray, raw), note


def drawing_points(strokes: list, aspect: float, smoothing: float) -> np.ndarray:
    return fourier.prepare(outline.strokes_to_outline(strokes, aspect), smoothing)


@st.cache_data(show_spinner=False, max_entries=30)
def spectrum(points: np.ndarray) -> fourier.Spectrum:
    return fourier.transform(points)


@st.cache_data(show_spinner=False, max_entries=30)
def xy_spectrum(points: np.ndarray) -> xy.XYSpectrum:
    return xy.transform(points)


@st.cache_data(show_spinner=False, max_entries=30)
def accuracy_rows(points: np.ndarray, ks: tuple[int, ...], off: tuple = (), separate: bool = False) -> pd.DataFrame:
    method = xy if separate else fourier
    spec = method.transform(points)
    rows = [{"Steps (N)" if separate else "Circles": k, **method.accuracy(spec, k, off=off)} for k in ks]
    return pd.DataFrame(rows)


def make_gif(spec: fourier.Spectrum | xy.XYSpectrum, k: int, settings: dict) -> bytes:
    # settings is a snapshot taken during the run: this runs on another thread after it
    if isinstance(spec, xy.XYSpectrum):
        return render_gif(None, None, spec.target, k, xy=spec, **settings)
    return render_gif(spec.coeffs, spec.freqs, spec.target, k, **settings)


def make_mp4(spec: fourier.Spectrum | xy.XYSpectrum, k: int, settings: dict) -> bytes:
    if isinstance(spec, xy.XYSpectrum):
        return render_mp4(None, None, spec.target, k, xy=spec, **settings)
    return render_mp4(spec.coeffs, spec.freqs, spec.target, k, **settings)


def store_drawing():
    trig = st.session_state["pad"].drawing
    if trig:
        st.session_state.drawing = trig


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Figure", divider="gray")
    if st.session_state.get("source", "Figures") not in SOURCES:  # Christmas left open after 6 January
        del st.session_state["source"]  # back to the default, Figures
    source = st.segmented_control(
        "Source", SOURCES, default="Figures", required=True, key="source",
        format_func=lambda s: f"{SOURCE_ICONS[s]} {s}",
    )
    christmas = source == "Christmas"
    if st.session_state.get("last_source") != source:
        if christmas:
            st.snow()
        st.session_state.last_source = source

    upload = None
    smoothing = 0.0
    if source == "Figures":
        figure = st.selectbox("Figure", list(shapes.STANDARD), index=list(shapes.STANDARD).index("Norway"),
                              key="fig_std")
    elif source == "Christmas":
        figure = st.selectbox("Christmas figure", list(shapes.CHRISTMAS), key="fig_xmas")
    elif source == "Upload":
        figure = "Uploaded image"
        upload = st.file_uploader("Image, SVG or GeoJSON",
                                  type=["png", "jpg", "jpeg", "webp", "bmp", "svg", "geojson", "json"],
                                  max_upload_size=outline.MAX_UPLOAD_MB,
                                  help=f"Pictures: up to {outline.MAX_UPLOAD_MB} MB and "
                                  f"{outline.MAX_PIXELS // 1_000_000} megapixels, 8- or 16-bit. "
                                  "SVG: vector drawings give an exact outline, with no pixel edges. "
                                  "GeoJSON: maps (countries, regions, coastlines) in longitude/latitude.")
        name = upload.name.lower() if upload is not None else ""
        vector = "svg" if name.endswith(".svg") else "geojson" if name.endswith((".geojson", ".json")) else None
        is_svg = vector is not None
        threshold, invert, low, high, detail = None, False, 50, 150, 5
        if is_svg:
            mode = st.segmented_control(
                "Outline from", ["Filled shape", "Paths as drawn"], default="Filled shape", required=True,
                key="svg_mode",
                help="Filled shape: all filled shapes (or map areas) merged, and their outer border traced: "
                "logos, silhouettes, countries made of regions. Paths as drawn: the lines exactly as drawn, "
                "including inner borders and map lines such as rivers. Separate parts are joined by "
                "connecting lines that the circles must draw too.")
        else:
            mode = st.segmented_control("Outline from", ["Silhouette", "Edges", "One line"], default="Silhouette",
                                        required=True,
                                        help="Silhouette: the largest dark shape on a light background. "
                                        "Edges: all edges found, joined into one path by connecting lines "
                                        "that the circles must draw too. One line: the picture as a "
                                        "one-line drawing, the pen never lifting; it jumps between strokes "
                                        "with short straight lines.")
            if mode == "Silhouette":
                auto = st.toggle("Automatic threshold", value=True)
                if not auto:
                    threshold = st.slider("Threshold", 0, 255, 128,
                                          help="Pixels darker than this count as the object.")
                invert = st.toggle("Invert (light object on dark background)", value=False)
            elif mode == "Edges":
                low, high = st.slider("Edge thresholds", 0, 400, (50, 150),
                                      help="Lower values find more (and fainter) edges.")
            else:
                detail = st.slider("Detail", 1, 10, 5,
                                   help="Low: a few long, clean strokes (fine with 300 circles). High: more "
                                   "features and small strokes (best with 1000–2000 circles). Drawings are "
                                   "traced along the middle of their lines, photos along their edges.")
        smooth_default = 0.0 if is_svg else 0.1 if mode == "One line" else 0.3
        smoothing = st.slider("Smoothing", 0.0, 3.0, smooth_default, 0.1, key=f"smooth_up_{is_svg}_{mode}",
                              help="Removes pixel jaggedness before the transform (% of outline length). "
                              "SVG outlines are exact, so they need none.")
    else:
        figure = "Your drawing"
        smoothing = st.slider("Smoothing", 0.0, 3.0, 0.5, 0.1,
                              help="Removes hand wobble before the transform (% of outline length).")

    st.header("Epicycles", divider="gray")
    separate = st.segmented_control(
        "Circle method", ["one", "xy"], default="one", required=True, key="method",
        format_func=lambda m: "One chain" if m == "one" else "Separate X and Y",
        help="One chain: the tip of a single chain is the pen. Separate X and Y: one chain sets the pen's "
        "sideways position, another its height. Both can draw the same curve.",
    ) == "xy"
    unit = "steps" if separate else "circles"
    k = st.select_slider("Number of steps (N)" if separate else "Number of circles", K_OPTIONS, value=300, key="k",
                         help="Up to 2000. Each step is one circle for X and one for Y; steps 1 to N are used."
                         if separate else "Up to 2000. Steps get coarser above 30 circles.")
    if separate:
        st.caption(f"N = {k}: {k} + {k} circles")
    order = st.segmented_control(
        "Chain order", ["size", "frequency"], default="size", required=True, disabled=separate,
        format_func=lambda o: "By size" if o == "size" else "By frequency",
        help="Always the largest circles are used. This only changes the order they are chained in: "
        "biggest first, or slowest-turning first.",
    )
    progressive = st.toggle("Progressive mode", value=True,
                            help=f"Start with few {unit} and add more after every full drawing.")
    step = st.segmented_control(f"{unit.capitalize()} added per cycle", [1, 5, 10, 20], default=5, required=True,
                                key="step", disabled=not progressive)
    speed = st.slider("Drawing speed", 1, 10, 5, help="5 = one full drawing in about 6 seconds.")

    st.header("Display", divider="gray")
    show_outline = st.toggle("Show target outline", value=True)
    opacity = st.slider("Outline opacity", 0, 100, 50, 5, format="%d%%", disabled=not show_outline)
    show_circles = st.toggle("Show circles", value=True)
    show_arrows = st.toggle("Show radius lines", value=True)
    follow = st.toggle("Follow the pen tip (zoom)", value=False, disabled=separate) and not separate
    zoom = st.slider("Zoom", 2, 20, 6, disabled=not follow)
    snow = st.toggle("Snow", value=True) if christmas else False


# --------------------------------------------------------------------------- main
st.title("Fourier epicycle drawing")
st.caption("Spinning circles chained tip to tail redraw a figure. Each circle is one term of the "
           "discrete Fourier transform of the outline.")

with st.expander("The mathematics behind the circles", icon=":material/function:"):
    st.markdown(
        "The outline is sampled at $N = 4096$ points, evenly spaced along its length, and each "
        "point is written as a complex number:"
    )
    st.latex(r"z_n = x_n + i\,y_n, \qquad n = 0, 1, \dots, N-1")
    st.markdown("The discrete Fourier transform of these points gives $N$ coefficients:")
    st.latex(r"c_k = \frac{1}{N}\sum_{n=0}^{N-1} z_n\, e^{-i 2\pi k n / N}")
    st.markdown(
        "with frequencies $k = -N/2, \\dots, -1, 0, 1, \\dots, N/2 - 1$, positive and negative. "
        "Adding the terms back up reconstructs the outline, with $t$ running from 0 to 1 once "
        "round the figure:"
    )
    st.latex(r"z(t) = \sum_k c_k\, e^{i 2\pi k t}")
    st.markdown(
        "- Each coefficient $c_k$ is one **frequency component**, drawn as one circle.\n"
        "- Its magnitude $|c_k|$ is the circle's **radius**.\n"
        "- Its phase $\\arg c_k$ is the **starting angle** of the radius line.\n"
        "- Its frequency $k$ is the **speed and direction**: $|k|$ turns per drawing, "
        "anticlockwise for $k > 0$, clockwise for $k < 0$ ($k = 0$ is the fixed centre).\n"
        "- Chained tip to tail, the **end of the last radius** traces $z(t)$.\n\n"
        "With all $N$ terms, $z(n/N) = z_n$ exactly. The app uses the circles with the **largest** "
        "radii first: a few give the rough shape, many small ones add the detail. Figures made of "
        "several parts (islands, letters, separate strokes) are joined into one closed path by short "
        "connecting lines walked out and back; the circles draw these too, so they cost extra circles "
        "and show as thin spurs at low counts."
    )
    st.markdown("**Separate X and Y** treats the two coordinates as two ordinary Fourier series:")
    st.latex(r"x(t) = a_0 + \sum_{k=1}^{N} a_k \cos(2\pi k t) + b_k \sin(2\pi k t)")
    st.latex(r"y(t) = c_0 + \sum_{k=1}^{N} c_k \cos(2\pi k t) + d_k \sin(2\pi k t)")
    st.markdown(
        "Each step $k$ is one circle per coordinate, with radius $\\sqrt{a_k^2 + b_k^2}$ for $x$ and "
        "$\\sqrt{c_k^2 + d_k^2}$ for $y$. The $2N$ circles draw the same curve as a single chain with "
        "every frequency from $-N$ to $N$."
    )

# ---- get the outline
points = None
if source in ("Figures", "Christmas"):
    points = preset_points(figure)
elif source == "Upload":
    if upload is None:
        st.info("Upload a picture, an SVG or a GeoJSON map in the sidebar. Logos, silhouettes and simple "
                "drawings on a plain background work best; SVG and GeoJSON give the most precise outlines.",
                icon=":material/upload:")
    elif is_svg:
        try:
            points, preview = vector_points(upload.getvalue(), vector, mode, smoothing)
            with st.expander("Extracted outline", expanded=True, icon=":material/image:"):
                c1, _ = st.columns(2)
                c1.image(preview, caption=f"Shapes found in the {'SVG' if vector == 'svg' else 'GeoJSON'} "
                         "(grey) and the outline the circles will draw (gold)", width="stretch")
        except ValueError as err:
            st.error(str(err), icon=":material/error:")
    else:
        try:
            points, preview, note = upload_points(upload.getvalue(), mode, threshold, invert, low, high,
                                                  smoothing, detail)
            with st.expander("Extracted outline", expanded=True, icon=":material/image:"):
                if mode == "Edges":
                    st.caption("Separate edges are joined by connecting lines walked out and back. "
                               "The circles draw these too, which can affect the reconstruction.")
                c1, c2 = st.columns(2)
                c1.image(upload.getvalue(), caption="Your picture", width="stretch")
                c2.image(preview, caption="Outline the circles will draw" + note, width="stretch")
        except ValueError as err:
            st.error(str(err), icon=":material/error:")
else:
    with st.container(border=True):
        st.markdown("**Draw your figure**, then press *Use drawing*.")
        drawing_pad(key="pad", on_drawing=store_drawing)
    drawn = st.session_state.get("drawing")
    if drawn:
        try:
            points = drawing_points(drawn["strokes"], drawn.get("aspect", 1.0), smoothing)
        except ValueError as err:
            st.error(str(err), icon=":material/error:")

if points is None:
    st.stop()

spec = xy_spectrum(points) if separate else spectrum(points)
figure_id = f"{source}|{figure}|{hash(points.tobytes())}"
anim = st.container()  # the animation goes here, above the on/off control it depends on

# ---- circles switched off
with st.expander("Switch circles off", icon=":material/tune:"):
    if separate:
        # the 2000 largest of both chains, by (coordinate, step)
        both = {(axis, i + 1): float(r) for axis, coeffs in (("x", spec.x), ("y", spec.y))
                for i, r in enumerate(np.abs(coeffs[: fourier.MAX_EPICYCLES]))}
        radius = dict(sorted(both.items(), key=lambda item: -item[1])[: fourier.MAX_EPICYCLES])
    else:
        radius = {int(f): float(abs(c)) for f, c in zip(spec.freqs[: fourier.MAX_EPICYCLES],
                                                        spec.coeffs[: fourier.MAX_EPICYCLES])}
    off = st.multiselect(
        "Circles switched off", list(radius), key=f"off_{'xy_' if separate else ''}{figure_id}",
        format_func=lambda f: (f"{f[0].upper()}, step {f[1]}, radius {radius[f]:.4f}" if separate
                               else f"{f:+d} turns, radius {radius[f]:.4f}"),
        placeholder="None: every circle is on",
        help="Listed largest first, by "
        + ("coordinate and step (turns per drawing). " if separate
           else "frequency (turns per drawing; negative = clockwise). ")
        + "A switched-off circle keeps its place in the chain with radius 0, so you see the figure without that "
        "frequency. Only circles among the ones in use make a difference.",
    )
    off = tuple(sorted(off))
    in_use = {f for f in radius if f[1] <= k} if separate else set(spec.freqs[:k].tolist())
    if off:
        n_used = sum(f in in_use for f in off)
        st.caption(f"{n_used} of the {2 * k if separate else k} circles in use switched off."
                   + (f" {len(off) - n_used} more are outside the ones in use." if n_used < len(off) else ""))

if separate:
    spec_on = xy.switch_off(spec, off)
    layout = xy.layout(spec_on)
    terms = [[i + 1, *(round(float(v), 6) for v in (cx.real, cx.imag, cy.real, cy.imag))]
             for i, (cx, cy) in enumerate(zip(spec_on.x[: fourier.MAX_EPICYCLES], spec_on.y))]
else:
    spec_on = fourier.switch_off(spec, off)
    layout = None
    terms = [[int(f), round(float(c.real), 6), round(float(c.imag), 6)]
             for f, c in zip(spec_on.freqs[: fourier.MAX_EPICYCLES], spec_on.coeffs[: fourier.MAX_EPICYCLES])]
target = points[::2].round(5).tolist()  # 2048 points are plenty for the faint outline
sig = f"{figure_id}|{off}|{separate}"

# ---- the animation
with anim:
    epicycle_canvas({
        "sig": sig,
        "terms": terms,
        "xy": layout,
        "target": target,
        "k": int(k),
        "order": order,
        "progressive": bool(progressive),
        "step": int(step),
        "cycleSeconds": 30.0 / speed,
        "showOutline": bool(show_outline),
        "outlineAlpha": opacity / 100.0,
        "showCircles": bool(show_circles),
        "showArrows": bool(show_arrows),
        "follow": bool(follow),
        "zoom": float(zoom),
        "christmas": christmas,
        "snow": bool(snow),
        "height": 640,
    })

# ---- accuracy for the chosen number of circles
acc = (xy if separate else fourier).accuracy(spec, k, off=off)
st.subheader((f"Accuracy with N = {k} ({k} + {k} circles)" if separate else f"Accuracy with {k} circles") + (f", {len(off)} switched off" if off else ""))
with st.container(horizontal=True):
    for key in ("mean_dev", "hausdorff", "energy", "iou"):
        st.metric(fourier.METRIC_LABELS[key], f"{acc[key]:.2f} %", help=fourier.METRIC_HELP[key],
                  border=True)

tab_table, tab_curve, tab_spec, tab_gif = st.tabs(
    ["Comparison table", f"Accuracy vs {unit}", "Circle sizes", "Export GIF / MP4"]
)

with tab_table:
    ks = tuple(sorted(set(TABLE_KS) | {int(k)}))
    table = accuracy_rows(points, ks, off, separate)
    count = table.columns[0]  # "Circles" or "Steps (N)"
    table.insert(1, "Current", table[count] == k)
    st.dataframe(
        table, hide_index=True,
        column_config={
            count: st.column_config.NumberColumn(count),
            "Current": st.column_config.CheckboxColumn("Your setting"),
            "mean_dev": st.column_config.NumberColumn(fourier.METRIC_LABELS["mean_dev"], format="%.2f %%",
                                                      help=fourier.METRIC_HELP["mean_dev"]),
            "hausdorff": st.column_config.NumberColumn(fourier.METRIC_LABELS["hausdorff"], format="%.2f %%",
                                                       help=fourier.METRIC_HELP["hausdorff"]),
            "energy": st.column_config.ProgressColumn(fourier.METRIC_LABELS["energy"], format="%.2f %%",
                                                      min_value=0, max_value=100,
                                                      help=fourier.METRIC_HELP["energy"]),
            "iou": st.column_config.ProgressColumn(fourier.METRIC_LABELS["iou"], format="%.2f %%",
                                                   min_value=0, max_value=100, help=fourier.METRIC_HELP["iou"]),
        },
    )
    st.caption("Mean and Hausdorff distance: lower is better (% of the figure's size). "
               "Energy and overlap: higher is better. Overlap (IoU) is measured on "
               f"{fourier.IOU_RASTER} × {fourier.IOU_RASTER} pixel rasters, so it depends on that resolution.")

with tab_curve:
    curve_ks = tuple(sorted(set(np.unique(np.round(np.logspace(0, np.log10(fourier.MAX_EPICYCLES), 40)).astype(int)).tolist())
                            | {int(k)}))
    curve = accuracy_rows(points, curve_ks, off, separate).rename(columns=fourier.METRIC_LABELS)
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.2f%%"},
            "dataset": {"source": curve},
            "xAxis": {"type": "log", "name": count, "min": 1, "max": fourier.MAX_EPICYCLES},
            "yAxis": {"type": "value", "name": "%", "min": 0, "max": 100},
            "series": [
                {"type": "line", "showSymbol": False, "encode": {"x": count, "y": label},
                 "name": label,
                 **({"markLine": {"symbol": "none", "data": [{"xAxis": int(k), "name": "Your setting"}]}}
                    if i == 0 else {})}
                for i, label in enumerate(fourier.METRIC_LABELS.values())
            ],
        },
        height=380, key="acc_curve",
        alt=f"Accuracy improves as {unit} are added; marked at your setting of {k} {unit}",
    )

with tab_spec:
    if separate:
        steps = np.arange(1, 61)
        bars = {"Step": steps.astype(str)}
        series = []
        for axis, coeffs, colour in (("x", spec.x, "#6ec8ff"), ("y", spec.y, "#ffd166")):
            r = np.abs(coeffs[:60])
            is_off = np.array([(axis, int(n)) in off for n in steps])
            for name, show, col in ((f"{axis.upper()} in use", (steps <= k) & ~is_off, colour),
                                    (f"{axis.upper()} not in use", (steps > k) & ~is_off, "#6b6b78"),
                                    (f"{axis.upper()} switched off", is_off, "#ff4d5e")):
                if show.any():
                    bars[name] = np.where(show, r, np.nan)
                    series.append({"type": "bar", "stack": axis, "name": name,
                                   "encode": {"x": "Step", "y": name}, "itemStyle": {"color": col}})
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                "dataset": {"source": pd.DataFrame(bars)},
                "xAxis": {"type": "category", "name": "Step"},
                "yAxis": {"type": "value", "name": "Radius"},
                "series": series,
            },
            height=360, key="spectrum_xy",
            alt="Circle radius of X and Y for each step; the first steps are the largest",
        )
        st.caption("Circle radius of X and Y for steps 1 to 60 (turns per drawing).")
    else:
        amp = np.abs(spec.coeffs)
        used_mask = np.zeros(len(amp), bool)
        used_mask[:k] = True
        off_mask = np.isin(spec.freqs, list(off))
        window = np.abs(spec.freqs) <= 60
        df = pd.DataFrame({"Frequency": spec.freqs[window], "amp": amp[window], "used": used_mask[window],
                           "off": off_mask[window]})
        df = df.sort_values("Frequency")
        df["In use"] = np.where(df["used"] & ~df["off"], df["amp"], np.nan)
        df["Not in use"] = np.where(df["used"] | df["off"], np.nan, df["amp"])
        df["Switched off"] = np.where(df["off"], df["amp"], np.nan)
        df["Frequency"] = df["Frequency"].astype(str)
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.4f"},
                "dataset": {"source": df[["Frequency", "In use", "Not in use", "Switched off"]]},
                "xAxis": {"type": "category", "name": "Turns per drawing"},
                "yAxis": {"type": "value", "name": "Radius"},
                "series": [
                    {"type": "bar", "stack": "a", "name": "In use", "encode": {"x": "Frequency", "y": "In use"},
                     "itemStyle": {"color": "#ffd166"}},
                    {"type": "bar", "stack": "a", "name": "Not in use",
                     "encode": {"x": "Frequency", "y": "Not in use"}, "itemStyle": {"color": "#6b6b78"}},
                    {"type": "bar", "stack": "a", "name": "Switched off",
                     "encode": {"x": "Frequency", "y": "Switched off"}, "itemStyle": {"color": "#ff4d5e"}},
                ],
            },
            height=360, key="spectrum",
            alt="Circle radius for each rotation speed; the slow circles are the largest",
        )
        st.caption("Circle radius for each rotation speed from −60 to +60 turns per drawing. "
                   "Negative speeds turn clockwise.")

with tab_gif:
    gif_prog = st.toggle("Progressive", value=bool(progressive), key="gif_prog",
                         help=f"Draw one full cycle for each number of {unit} you choose.")
    stage_key = f"gif_stages_{k}"
    presets = {
        "Default": sorted(set(GIF_STAGE_DEFAULT) | {int(k)}),
        "One by one": list(range(1, 21)),
        "Doubling": [2**i for i in range(11)] + [2000],
        "Tens": list(range(10, 101, 10)),
        "Big steps": [1, 10, 50, 100, 500, 1000, 2000],
    }
    stage_opts = sorted(set(GIF_STAGE_OPTIONS) | {int(k)} | {n for v in presets.values() for n in v})

    def use_preset():
        name = st.session_state.get("gif_preset")
        if name:
            st.session_state[stage_key] = presets[name]
        st.session_state.gif_preset = None

    st.pills("Quick fill", list(presets), key="gif_preset", on_change=use_preset, disabled=not gif_prog,
             help="Fill the stages with a ready-made series; you can still add or remove numbers after.")
    picked = st.multiselect(
        f"{unit.capitalize()} per stage", stage_opts, default=presets["Default"],
        key=stage_key, disabled=not gif_prog, accept_new_options=True,
        placeholder="Pick or type a number, then press Enter",
        help=f"Pick from the list or type any number from 1 to {fourier.MAX_EPICYCLES} and press Enter. "
             "Each stage draws one full cycle, from fewest to most.",
    )
    stages, skipped = set(), []
    for v in picked:
        try:
            n = int(float(str(v).strip()))
        except ValueError:
            n = 0
        if 1 <= n <= fourier.MAX_EPICYCLES:
            stages.add(n)
        else:
            skipped.append(str(v))
    if gif_prog and skipped:
        st.caption(f"Left out: {', '.join(skipped)} (stages must be whole numbers from 1 to "
                   f"{fourier.MAX_EPICYCLES}).")
    seconds = st.slider("Drawing time, seconds", 2, 60, 20 if gif_prog else 8, key=f"gif_secs_{gif_prog}",
                        help="Time spent drawing, shared equally between the stages. The finished drawing "
                        "is held briefly after each stage, so the video plays a little longer.")
    used = sorted(stages) if gif_prog and stages else [int(k)]
    n_stages = len(gif_stages(used[-1], used[:-1]))
    t_gif, t_mp4 = gif_timing(seconds, n_stages), video_timing(seconds, n_stages)
    length = (f"{t_mp4.total:.1f} s" if abs(t_gif.total - t_mp4.total) < 0.25
              else f"GIF {t_gif.total:.1f} s, MP4 {t_mp4.total:.1f} s")
    detail = f"{t_mp4.drawing:.1f} s drawing + {t_mp4.pauses:.1f} s pauses"
    if len(used) > 1:
        st.markdown(f"**{len(used)} stages**: " + ", ".join(str(m) for m in used)
                    + f" {unit}. Plays for **{length}** ({detail}).")
    else:
        st.markdown(f"One full drawing with **{used[0]} {unit}**. Plays for **{length}** ({detail}).")
    st.caption("GIF: 600 × 600 pixels, plays anywhere. MP4: 720 × 720 pixels, H.264 video, much smaller and "
               "smoother; best for LinkedIn and other social media. Many circles or a long duration can "
               "take up to a minute to make.")
    settings = dict(order=order, show_outline=bool(show_outline), outline_alpha=opacity / 100.0,
                    show_circles=bool(show_circles), show_arrows=bool(show_arrows), christmas=christmas,
                    seconds=float(seconds), stages=used[:-1])
    last = used[-1]
    safe = "".join(ch if ch.isalnum() else "_" for ch in figure.lower()).strip("_")
    stem = (f"fourier_{safe}_{last}_{'xy_steps' if separate else 'circles'}{'_progressive' if len(used) > 1 else ''}"
            f"{f'_{len(off)}_off' if off else ''}")
    b1, b2, _ = st.columns([1, 1, 1])
    with b1:
        st.download_button(
            "Download GIF", data=partial(make_gif, spec_on, last, settings), file_name=f"{stem}.gif",
            mime="image/gif", icon=":material/gif_box:", type="primary", on_click="ignore", width="stretch",
        )
    with b2:
        st.download_button(
            "Download MP4", data=partial(make_mp4, spec_on, last, settings), file_name=f"{stem}.mp4",
            mime="video/mp4", icon=":material/movie:", type="primary", on_click="ignore", width="stretch",
        )
