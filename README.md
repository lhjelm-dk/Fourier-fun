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

- 26 standard figures (including two maps of Denmark, Greenland, the Faroe Islands, Norway,
  J. Fourier and a puzzled geologist) and 7 Christmas figures, among them a sleigh with reindeer
  (snow, red/green/gold line, a snow burst on entry); the Christmas source only appears from
  1 December to 6 January, Danish time
- Upload a picture: **Silhouette** (largest dark shape, automatic or manual threshold, invert) or
  **Edges** (all edges joined into one path) or **One line** (the picture as a one-line drawing:
  drawings traced along the middle of their lines, photos along their edges, the strokes ordered
  so the pen's jumps between them stay short; a Detail slider from 1 to 10), with a preview of
  the extracted outline;
  up to 15 MB and 40 megapixels, 8- or 16-bit
- Upload an SVG for an exact outline: **Filled shape** (filled shapes merged, outer border traced;
  logos, silhouettes, maps) or **Paths as drawn** (the lines themselves; line drawings). Reads paths
  with curves and arcs, polygons, polylines, lines, rectangles, circles and ellipses, with transforms;
  transparent, hidden and white-filled shapes are left out; text, images and `<use>` copies are ignored
- Upload a GeoJSON map (.geojson or .json): polygons and multipolygons as areas, lines as paths,
  points ignored; drawn in the same equal-area projection as the built-in countries, and kept
  together across the 180° meridian. Same two modes as SVG
- Draw your own figure on a pad (separate strokes are joined by short bridges, not end to start)
- 1–2000 circles (default 300; outlines have 4096 points), chained by size (default) or by frequency
- Circle method: **One chain** (default) or **Separate X and Y**, two chains drawing x(t) and y(t) as
  ordinary Fourier series (steps 1 to N, one circle each), joined to the pen by dashed lines
- Progressive mode (default on): adds 1, 5 (default), 10 or 20 circles after each full drawing
- Drawing speed, target outline on/off with opacity (default 50%), circles, radius lines,
  and a zoom that follows the pen tip
- Smoothing slider for uploads and drawings
- Switch individual circles (frequencies) off to see what each one adds; applies to the
  animation, the measures, the charts and the exports
- Accuracy: symmetric mean distance, approximate Hausdorff distance, energy captured and area
  overlap (IoU, measured on a 400 × 400 raster, so it depends on that resolution),
  a comparison table (1–2000 circles), an accuracy-vs-circles chart and a circle-size chart
- GIF and MP4 export, optionally progressive (one cycle per chosen number of circles); the
  chosen time is the drawing time, and the app shows the full playback length including pauses
- "The mathematics behind the circles": the transform, the reconstruction and what each
  coefficient means

## Folder layout

```
app.py                  the Streamlit page
run.ps1                 starts the app (creates .venv on first run)
requirements.txt
.streamlit/config.toml  dark theme
epicycles/              the code (svg.py reads uploaded SVG files)
  fourier.py              resampling, smoothing, transform, reconstruction, accuracy measures
  xy.py                   separate Fourier series for x and y: coefficients, accuracy, layout
  outline.py              image -> outline (silhouette, edges); joins parts into one closed path
  shapes.py               the 33 preset figures
  components.py           browser animation canvas and drawing pad (custom components v2)
  gif_export.py           GIF (Pillow) and MP4 (H.264 via imageio-ffmpeg) export
data/                   outlines built by the tools (committed)
  countries/              denmark, denmark_bornholm, greenland, faroe_islands, norway
  drawings/               j_fourier, little_mermaid, geologist, sleigh, snowman_and_tree, santa_face
source_images/          your pictures and SVG maps (not in git)
tools/                  build and check scripts
  natural_earth.py        Denmark and Greenland from Natural Earth 1:10m (public domain)
  svg_map.py              Norway (ultimaps.com), Denmark with Bornholm and the Faroe Islands
                          (mapsvg.com) from SVG maps
  simplify_drawing.py     J. Fourier, the Little Mermaid, the geologist and the one-line Christmas drawings
  contact_sheet.py        renders every figure to one PNG for checking
tests/
```

Each tool's docstring gives the exact command to rebuild its outlines.
Map and picture credits: Natural Earth (public domain), ultimaps.com (Norway),
MapSVG / mapsvg.com (Denmark with Bornholm, Faroe Islands), azcoloring.com (Little Mermaid colouring page).

Figures made of several parts (islands, letters, holes) become one closed curve: each part is
joined at its nearest point by a short bridge that is walked out and back.
"Hello" and "Merry Christmas" use a handwriting font installed on the computer (Segoe Script on
Windows, with fallbacks).

## Tests

```powershell
.venv\Scripts\python -m pytest -q tests
```
