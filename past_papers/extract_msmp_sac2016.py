"""Extract every reported curve and number from the MSMP paper.

    van Dam, van Ginkel, Kuipers, Nijenhuis, Vandic, Frasincar.
    Duplicate detection in Web shops using LSH to reduce the number of computations. SAC 2016.

Its Figures 2-4 are vector graphics, so the plotted lines are stored in the PDF as
exact coordinates. For every line on a page the script
  1. finds the figure it belongs to (the nearest "Figure N:" caption below it),
  2. calibrates its axes on the numeric tick labels around it (value = a + b * position),
  3. converts every corner of the line to (fraction of comparisons, value).
It also reads the values stated in the text.

    python extract_msmp_sac2016.py sac2016.pdf msmp_sac2016.csv

Needs:  pip install pymupdf

Notes on the figures
  Fig. 2  pair completeness of the LSH step (evaluated with a perfect similarity function)
  Fig. 3  pair quality; the caption reads "fraction of lost duplicates" but the axis says
          pair quality. The paper defines PQ on [0, 2], so it is not D_f / N_c; the y-axis
          is cut at 0.25.
  Fig. 4  F1 of MSMP (black) and the MSM benchmark (red dotted line)
"""
import csv
import re
import sys

import pymupdf

PAPER = "van Dam et al. 2016 (MSMP)"
NUMBER = re.compile(r"^-?\d*\.?\d+$")
METRIC = {2: "pair_completeness", 3: "pair_quality", 4: "f1"}


def fit(pairs):
    # least squares: value = a + b * position
    n = len(pairs)
    mp = sum(p for p, _ in pairs) / n
    mv = sum(v for _, v in pairs) / n
    b = sum((p - mp) * (v - mv) for p, v in pairs) / sum((p - mp) ** 2 for p, _ in pairs)
    return lambda p: mv + b * (p - mp)


def axes(page, rect, margin=40):
    # tick labels near the plot: the row with most numbers is the x axis, numbers left of it the y axis
    box = pymupdf.Rect(rect.x0 - margin, rect.y0 - margin, rect.x1 + margin, rect.y1 + margin)
    words = [w for w in page.get_text("words") if NUMBER.match(w[4]) and pymupdf.Rect(w[:4]).intersects(box)]
    rows = {}
    for w in words:
        rows.setdefault(round(w[3]), []).append(w)
    x_labels = max(rows.values(), key=len)
    y_labels = [w for w in words if w not in x_labels and w[2] <= rect.x0 + 5]
    fx = fit([((w[0] + w[2]) / 2, float(w[4])) for w in x_labels])
    fy = fit([((w[1] + w[3]) / 2, float(w[4])) for w in y_labels])
    return fx, fy


def caption_below(page, rect):
    # the "Figure N:" caption closest below the plot
    best = None
    for block in page.get_text("blocks"):
        m = re.match(r"Figure (\d+):", block[4])
        if m and block[1] >= rect.y1 and (best is None or block[1] < best[0]):
            best = (block[1], int(m.group(1)), " ".join(block[4].split()))
    return best[1], best[2]


def points(drawing):
    pts = []
    for item in drawing["items"]:
        if item[0] == "l":
            for p in (item[1], item[2]):
                if not pts or abs(pts[-1][0] - p.x) > 1e-6 or abs(pts[-1][1] - p.y) > 1e-6:
                    pts.append((p.x, p.y))
    return pts


def figures(doc):
    rows = []
    for page in doc:
        drawings = page.get_drawings()
        curves = [(d, points(d)) for d in drawings if len(points(d)) >= 6]
        for drawing, pts in curves:
            number, caption = caption_below(page, drawing["rect"])
            fx, fy = axes(page, drawing["rect"])
            for x, y in pts:
                rows.append({"paper": PAPER, "source": f"Fig. {number}", "method": "MSMP", "metric": METRIC[number],
                             "fraction": round(max(fx(x), 0.0), 5), "value": round(fy(y), 5),
                             "extraction": "vector vertex", "note": caption})
            # a red (dashed) horizontal line in the same plot = the MSM benchmark
            for d in drawings:
                c = d.get("color")
                if c and c[0] > 0.5 and c[1] < 0.5 and drawing["rect"].x0 - 1 <= d["rect"].x0 and \
                        abs(d["rect"].y0 - d["rect"].y1) < 0.5 and d["rect"].width > 0.5 * drawing["rect"].width:
                    rows.append({"paper": PAPER, "source": f"Fig. {number}", "method": "MSM", "metric": METRIC[number],
                                 "fraction": 1.0, "value": round(fy(d["rect"].y0), 4),
                                 "extraction": "vector line", "note": "benchmark line (all pairs compared)"})
    return rows


def text_values(doc):
    text = re.sub(r"\s+", " ", " ".join(page.get_text() for page in doc))
    rows = []
    stated = [
        (r"Performing (\d+\.\d+)% of the pairwise comparisons gives a recall of (\d\.\d+)", "MSMP", "pair_completeness"),
        (r"when (\d+\.\d+)% of the comparisons are per- ?formed, .*? pair completeness of (\d\.\d+)", "MSMP", "pair_completeness"),
        (r"with (\d+)% of the comparisons we achieved an F1 ?-measure of (\d\.\d+)", "MSMP", "f1"),
        (r"pair completeness for (\d+\.\d+)% of the comparisons is (\d\.\d+)", "MSMP", "pair_completeness"),
    ]
    m = re.search(r"pair completeness of (0\.\d+) is already achieved when the number of pairwise com- ?parisons "
                  r"is reduced with more than (\d+)%", text)
    if m:
        rows.append({"paper": PAPER, "source": "text", "method": "MSMP", "metric": "pair_completeness",
                     "fraction": round(1 - float(m.group(2)) / 100, 4), "value": float(m.group(1)),
                     "extraction": "text", "note": "'more than 97% reduction', i.e. at most this fraction"})
    for pattern, method, metric in stated:
        for m in re.finditer(pattern, text):
            rows.append({"paper": PAPER, "source": "text", "method": method, "metric": metric,
                         "fraction": round(float(m.group(1)) / 100, 5), "value": float(m.group(2)), "extraction": "text",
                         "note": m.group(0)[:120] + (" (Fig. 2 puts 0.44 at 1.2%: likely a typo)"
                                                     if "0.1%" in m.group(0) or m.group(1) == "0.1" else "")})
    m = re.search(r"F1 ?-measure of our benchmark, which is (0\.\d+)", text)
    if m:
        rows.append({"paper": PAPER, "source": "text", "method": "MSM", "metric": "f1", "fraction": 1.0,
                     "value": float(m.group(1)), "extraction": "text", "note": "MSM benchmark, 100 bootstraps"})
    return rows


def main():
    doc = pymupdf.open(sys.argv[1])
    rows = figures(doc) + text_values(doc)
    with open(sys.argv[2], "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["paper", "source", "method", "metric", "fraction", "value",
                                                  "extraction", "note"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["source"], row["method"], row["metric"], row["fraction"], row["value"], row["extraction"])
    print("wrote", len(rows), "rows to", sys.argv[2])


if __name__ == "__main__":
    main()
