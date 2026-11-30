"""Extract every reported curve and number from the MSMP+ paper.

    Hartveld, van Keulen, Mathol, van Noort, Plaatsman, Frasincar, Schouten.
    An LSH-based model-words-driven product duplicate detection method. CAiSE 2018.

Its Figures 2-5 are embedded raster images (560 x 420 pixels, MATLAB grey-scale
lines), so values are read from pixels:
  1. take each figure image out of the PDF and find its caption ("Fig. N.") below it,
  2. find the axes (the longest black column and row) and their tick marks,
  3. map ticks to values with the axis ranges printed on the figure (FIGURES below),
  4. for every pixel column, take the pixels of each series' grey level and report
     their median height as the value at that fraction of comparisons.
Resolution: about 0.0023 in x and 0.003 (Figs. 2-4) or 0.0016 (Fig. 5) in y.
Pixels within 3 columns of the y-axis are skipped (black lines merge with the
axis there), so values start at a fraction of about 0.01.

    python extract_msmpplus_caise2018.py caise2018a.pdf msmpplus_caise2018.csv

Needs:  pip install pymupdf pillow

Notes on the figures
  Fig. 2  pair completeness of the LSH step
  Fig. 3  pair quality of the LSH step
  Fig. 4  "F1-measure" of the LSH step: reaches ~1, so it is NOT the harmonic mean of the
          pair quality and completeness in Figs. 2-3 (that is at most ~0.33 here); it is
          probably F1 with a perfect classifier on the candidates. Not comparable with F1*.
  Fig. 5  final F1 after MSM (MSMP, MSMP+ and the MSM benchmark)
"""
import csv
import io
import re
import statistics
import sys

import pymupdf
from PIL import Image

PAPER = "Hartveld et al. 2018 (MSMP+)"
BLACK, DARK, MID, LIGHT = (0, 0, 0), (76, 76, 76), (127, 127, 127), (204, 204, 204)

# Per figure: metric, axis ranges as printed on the figure, which grey is which series
# (read from the legend), and where the legend box is (pixels; left out of the trace).
LSH_SERIES = {DARK: "MSMP", MID: "MSMP (cleaned)", LIGHT: "MSMP (values)", BLACK: "MSMP+"}
BOTTOM_RIGHT, TOP_RIGHT = (385, 255, 560, 420), (385, 0, 560, 125)
FIGURES = {
    2: {"metric": "pair_completeness", "x_max": 1.0, "y_max": 1.0, "series": LSH_SERIES, "legend": BOTTOM_RIGHT},
    3: {"metric": "pair_quality", "x_max": 0.2, "y_max": 0.2, "series": LSH_SERIES, "legend": TOP_RIGHT},
    4: {"metric": "f1_lsh (not F1*)", "x_max": 1.0, "y_max": 1.0, "series": LSH_SERIES, "legend": BOTTOM_RIGHT},
    5: {"metric": "f1", "x_max": 1.0, "y_max": 0.5, "series": {DARK: "MSMP", MID: "MSMP+", BLACK: "MSM"},
        "legend": BOTTOM_RIGHT},
}


def caption_below(page, rect):
    best = None
    for block in page.get_text("blocks"):
        m = re.match(r"Fig\. (\d+)\.", block[4])
        if m and block[1] >= rect.y1 - 1 and (best is None or block[1] < best[0]):
            best = (block[1], int(m.group(1)), " ".join(block[4].split()))
    return best[1], best[2]


def black_run(px, x, y, dx, dy, limit):
    n = 0
    while n < limit and px[x + n * dx, y + n * dy] == BLACK:
        n += 1
    return n


def find_axes(im):
    px = im.load()
    W, H = im.size
    axis_x = max(range(W), key=lambda x: sum(px[x, y] == BLACK for y in range(H)))
    axis_y = max(range(H), key=lambda y: sum(px[x, y] == BLACK for x in range(W)))
    ys = [y for y in range(H) if px[axis_x, y] == BLACK]
    xs = [x for x in range(W) if px[x, axis_y] == BLACK]
    # tick marks: short black runs pointing into the plot (long runs are data lines)
    y_ticks = [y for y in range(min(ys), axis_y + 1) if 2 <= black_run(px, axis_x + 1, y, 1, 0, 12) < 10]
    x_ticks = [x for x in range(axis_x, max(xs) + 1) if 2 <= black_run(px, x, axis_y - 1, 0, -1, 12) < 10]
    y_ticks = [y for k, y in enumerate(y_ticks) if k == 0 or y - y_ticks[k - 1] > 2]   # one row per tick
    x_ticks = [x for k, x in enumerate(x_ticks) if k == 0 or x - x_ticks[k - 1] > 2]
    return axis_x, axis_y, x_ticks, y_ticks


def trace(im, config):
    px = im.load()
    W, H = im.size
    axis_x, axis_y, x_ticks, y_ticks = find_axes(im)
    x0, x1 = axis_x, max(x_ticks)            # x = 0 at the y-axis, x_max at the last tick
    y0, y1 = axis_y, min(y_ticks)            # y = 0 at the x-axis, y_max at the top tick
    fx = lambda x: (x - x0) * config["x_max"] / (x1 - x0)
    fy = lambda y: (y0 - y) * config["y_max"] / (y0 - y1)
    lx0, ly0, lx1, ly1 = config["legend"]
    rows = []
    for x in range(axis_x + 4, x1 + 1):
        for grey, name in config["series"].items():
            ys = [y for y in range(0, axis_y - 4)
                  if px[x, y] == grey and not (lx0 <= x < lx1 and ly0 <= y < ly1)]
            if ys:
                rows.append((name, round(fx(x), 4), round(fy(statistics.median(ys)), 4)))
    return rows, (x0, x1, y0, y1)


def figures(doc):
    rows = []
    for page in doc:
        for image in page.get_images():
            xref = image[0]
            rect = page.get_image_rects(xref)[0]
            number, caption = caption_below(page, rect)
            if number not in FIGURES:
                continue
            im = Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")
            config = FIGURES[number]
            traced, frame = trace(im, config)
            print(f"Fig. {number}: axes at pixels x {frame[0]}-{frame[1]}, y {frame[2]}-{frame[3]}; "
                  f"{len(traced)} points", file=sys.stderr)
            for name, x, y in traced:
                rows.append({"paper": PAPER, "source": f"Fig. {number}", "method": name, "metric": config["metric"],
                             "fraction": x, "value": y, "extraction": "raster trace (pixel column median)",
                             "note": caption})
    return rows


def text_values(doc):
    text = re.sub(r"\s+", " ", " ".join(page.get_text() for page in doc))
    rows = []

    def add(method, metric, fraction, value, sentence):
        rows.append({"paper": PAPER, "source": "text", "method": method, "metric": metric, "fraction": fraction,
                     "value": value, "extraction": "text", "note": sentence[:140]})

    m = re.search(r"performing (\d+)% of the number of pairwise comparisons a PC of (\d+)% is achieved with the "
                  r"MSMP\+ method, while with the MSMP method there is only a PC of (\d+)%", text)
    if m:
        add("MSMP+", "pair_completeness", int(m.group(1)) / 100, int(m.group(2)) / 100, m.group(0))
        add("MSMP", "pair_completeness", int(m.group(1)) / 100, int(m.group(3)) / 100, m.group(0))
    m = re.search(r"reduction of (\d+)% of pairwise comparisons for example, the MSMP method leads to an F-1 measure "
                  r"of (0\.\d+), while the MSMP\+ method for this reduction leads to a F-1 measure of (0\.\d+)", text)
    if m:
        fraction = round(1 - int(m.group(1)) / 100, 4)
        add("MSMP", "f1", fraction, float(m.group(2)), m.group(0))
        add("MSMP+", "f1", fraction, float(m.group(3)), m.group(0))
    m = re.search(r"F1-measure of the benchmark is equal to (0\.\d+)", text)
    if m:
        add("MSM", "f1", 1.0, float(m.group(1)), m.group(0) + " (quoted from the MSMP paper)")
    return rows


def main():
    doc = pymupdf.open(sys.argv[1])
    rows = figures(doc) + text_values(doc)
    with open(sys.argv[2], "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["paper", "source", "method", "metric", "fraction", "value",
                                                  "extraction", "note"])
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", len(rows), "rows to", sys.argv[2])


if __name__ == "__main__":
    main()
