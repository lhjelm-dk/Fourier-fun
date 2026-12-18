# Fourier epicycle drawing

A local Streamlit app where spinning circles (epicycles), chained tip to tail, redraw a figure.
Each circle is one term of the discrete Fourier transform of the figure's outline.

## Run

```powershell
.\run.ps1
```

This opens http://localhost:8510. The first run creates `.venv` with `uv` if it does not exist.
Or run it by hand: `.venv\Scripts\streamlit run app.py`.

## Features

- 24 standard figures (including Denmark, Greenland, the Faroe Islands, Norway and J. Fourier) and
  6 Christmas figures (snow, red/green/gold line, a snow burst on entry)
- Upload a picture: **Silhouette** (largest dark shape, automatic or manual threshold, invert) or
  **Edges** (all edges joined into one path), with a preview of the extracted outline
- Draw your own figure on a pad
- 1–2000 circles (default 20; outlines have 4096 points), chained by size (default) or by frequency
- Progressive mode (default on): adds 1, 5, 10 or 20 circles after each full drawing
- Drawing speed, target outline on/off with opacity (default 50%), circles, radius lines,
  and a zoom that follows the pen tip
- Smoothing slider for uploads and drawings
- Accuracy: mean deviation, worst gap (Hausdorff), energy captured and area overlap (IoU),
  a comparison table (1–2000 circles), an accuracy-vs-circles chart and a circle-size chart
- GIF export of one full drawing
- A short "How it works" explainer

## Files

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit page |
| `fourier.py` | Resampling, smoothing, the transform, reconstruction, accuracy measures |
| `outline.py` | Image → outline (silhouette, edges), joining several parts into one closed path |
| `shapes.py` | The 30 preset figures |
| `components.py` | Browser animation canvas and drawing pad (Streamlit custom components v2) |
| `gif_export.py` | GIF rendering with Pillow |
| `tools/contact_sheet.py` | Renders all presets to one PNG for checking |
| `tools/simplify_drawing.py` | Simplifies line drawings (Lars Santa, J. Fourier, the Little Mermaid) into `data/*.json` outlines |
| `tools/norway_from_svg.py` | Builds `data/norway.json` from the ultimaps.com county map (credit: ultimaps.com) |
| `data/denmark.json`, `greenland.json`, `faroe_islands.json` | Coastlines from Natural Earth 1:10m (public domain) |

Figures made of several parts (islands, letters, holes) become one closed curve: each part is
joined at its nearest point by a short bridge that is walked out and back.
"Hello" and "Merry Christmas" use a handwriting font installed on the computer (Segoe Script on
Windows, with fallbacks).

## Tests

```powershell
.venv\Scripts\python -m pytest -q tests
```
