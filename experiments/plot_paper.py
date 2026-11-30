
import math
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to a file, no window needed
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "pdf.fonttype": 42})

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAST = ROOT / "past_papers"

OURS, MSMP, MSMP_PLUS, MSM = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b"
TEXT, GRID = "#52514e", "#e6e5e0"
MIN_FRACTION = 1e-4                       # left edge of the log axis


def read(path: Path) -> list[dict[str, str]]:
    with open(path) as file:
        return list(csv.DictReader(file))


# (fraction, value) of one published series, sorted by fraction
def published(rows, source: str, method: str, metric: str) -> list[tuple[float, float]]:
    points = {}
    for row in rows:
        if row["source"] == source and row["method"] == method and row["metric"] == metric:
            fraction = float(row["fraction"])
            if fraction > 0:
                points[fraction] = float(row["value"])
    return sorted(points.items())


# a light running median over the pixel-traced curves (one point per pixel column)
def smooth(points: list[tuple[float, float]], width: int = 5) -> list[tuple[float, float]]:
    if len(points) < width:
        return points
    half = width // 2
    out = []
    for k in range(half, len(points) - half, half + 1):
        window = sorted(v for _, v in points[k - half:k + half + 1])
        out.append((points[k][0], window[half]))
    return out

# value of a curve at a fraction, interpolated linearly in log(fraction);
# None outside the curve's range
def value_at(points: list[tuple[float, float]], fraction: float) -> float | None:
    points = sorted(p for p in points if p[0] > 0)
    if not points or not points[0][0] <= fraction <= points[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= fraction <= x1:
            if x1 == x0:
                return y0
            w = (math.log(fraction) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return y0 + w * (y1 - y0)
    return points[-1][1]


BUDGETS = [0.001, 0.01, 0.02, 0.05]
PC_BUDGET = 0.03          # pair completeness is also compared at 3% of comparisons


# F1 of every method at a few fractions of comparisons and at all pairs
def f1_table(ours, ours_all_pairs, msmp_f1, msmp_plus_f1, msm_line, msmp_pc, msmp_plus_pc) -> list[dict]:
    ours_f1 = [(float(r["fraction"]), float(r["f1"])) for r in ours]
    ours_pc = [(float(r["fraction"]), float(r["pair_completeness"])) for r in ours]
    rows = []
    for name, points, all_pairs, pc in [("Ours", ours_f1, ours_all_pairs, ours_pc),
                                        ("MSMP (van Dam et al. 2016)", msmp_f1, msm_line, msmp_pc),
                                        ("MSMP+ (Hartveld et al. 2018)", msmp_plus_f1, msm_line, msmp_plus_pc)]:
        row = {"method": name}
        for budget in BUDGETS:
            row[f"f1_at_{budget:g}"] = value_at(points, budget)
        row["f1_all_pairs"] = all_pairs
        row[f"pc_at_{PC_BUDGET:g}"] = value_at(pc, PC_BUDGET)
        rows.append(row)
    return rows

# F1* = 2 PQ PC / (PQ + PC) at the fractions where both curves have a point
# (MSMP: the same vertices, tolerance 1e-4; MSMP+: pixel traces, tolerance 0.003)
def f1_star_from(pc, pq, tolerance: float) -> list[tuple[float, float]]:
    out = []
    for x, quality in pq:
        nearest = min(pc, key=lambda p: abs(p[0] - x))
        if abs(nearest[0] - x) <= tolerance and quality + nearest[1] > 0:
            out.append((x, 2 * quality * nearest[1] / (quality + nearest[1])))
    return out


def main() -> None:

    ours = read(RESULTS / "lsh_curve.csv")
    msmp_paper = read(PAST / "msmp_sac2016.csv")
    plus_paper = read(PAST / "msmpplus_caise2018.csv")

    pc_plus = smooth(published(plus_paper, "Fig. 2", "MSMP+", "pair_completeness"))
    references = {
        "pair_completeness": [("MSMP (reported)", MSMP,
                               published(msmp_paper, "Fig. 2", "MSMP", "pair_completeness")),
                              ("MSMP+ (reported)", MSMP_PLUS, pc_plus)],
        "pair_quality": [],
        "f1_star": [("MSMP $F_1^*$, upper bound", MSMP,
                     f1_star_from(published(msmp_paper, "Fig. 2", "MSMP", "pair_completeness"),
                                  published(msmp_paper, "Fig. 3", "MSMP", "pair_quality"), 1e-4)),
                    ("MSMP+ $F_1^*$, upper bound", MSMP_PLUS,
                     f1_star_from(pc_plus, smooth(published(plus_paper, "Fig. 3", "MSMP+", "pair_quality")),
                                  0.003))],
        "f1": [("MSMP (reported)", MSMP, published(msmp_paper, "Fig. 4", "MSMP", "f1")),
               ("MSMP+ (reported)", MSMP_PLUS,
                smooth(published(plus_paper, "Fig. 5", "MSMP+", "f1")))],
    }
    msm_line = next(float(r["value"]) for r in msmp_paper if r["method"] == "MSM" and r["source"] == "text")
    
    all_pairs_file = RESULTS / "all_pairs.csv"
    ours_all_pairs = float(read(all_pairs_file)[0]["f1"]) if all_pairs_file.exists() else None

    panels = [("pair_completeness", "$PC$"), ("pair_quality", "$PQ$"),
              ("f1_star", "$F_1^*$"), ("f1", "$F_1$")]
    figure, axes = plt.subplots(2, 2, figsize=(4.8, 2.6), sharex=True)

    for axis, (measure, title) in zip(axes.flat, panels):
        # published curves (for F1*: computed from their reported PC and PQ, an upper bound)
        for _, color, points in references[measure]:
            if points:
                axis.plot(*zip(*points), color=color, linewidth=1.1)
        if measure == "f1":
            axis.axhline(msm_line, color=MSM, linewidth=0.8, linestyle="--")

        # ours, with a +- 1 sd band when the curve has one
        xs = [float(r["fraction"]) for r in ours]
        ys = [float(r[measure]) for r in ours]
        if f"{measure}_sd" in ours[0]:
            sd = [float(r[f"{measure}_sd"]) for r in ours]
            axis.fill_between(xs, [y - s for y, s in zip(ys, sd)], [y + s for y, s in zip(ys, sd)],
                              color=OURS, alpha=0.15, linewidth=0)
        axis.plot(xs, ys, color=OURS, linewidth=1.4, zorder=3)

        axis.set_title(title, fontsize=8, loc="left", color="#0b0b0b", pad=2)
        axis.set_xscale("log")
        axis.set_xlim(MIN_FRACTION, 1.0)
        axis.set_ylim(0, 1.0 if measure in ("pair_completeness", "f1") else None)
        axis.grid(True, color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(which="both", colors=TEXT, labelsize=6.5, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)

    for axis in axes[1]:
        axis.set_xlabel("Fraction of comparisons", fontsize=7, color=TEXT, labelpad=1)

    # one short legend: colour = method
    from matplotlib.lines import Line2D
    legend = [Line2D([], [], color=OURS, linewidth=1.4, label="Ours"),
              Line2D([], [], color=MSMP, linewidth=1.1, label="MSMP"),
              Line2D([], [], color=MSMP_PLUS, linewidth=1.1, label="MSMP+"),
              Line2D([], [], color=MSM, linewidth=0.8, linestyle="--", label="MSM (all pairs)")]
    figure.legend(handles=legend, loc="upper center", ncol=4, fontsize=6.5, frameon=False,
                  bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.5)
    figure.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4, w_pad=0.8)

    RESULTS.mkdir(exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(RESULTS / f"paper_figure{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print("written:", RESULTS / "paper_figure.png", "and .pdf")

    # the table: F1 at the same budgets (published MSMP+ F1 is the pixel trace, smoothed)
    table = f1_table(ours, ours_all_pairs, references["f1"][0][2], references["f1"][1][2], msm_line,
                     references["pair_completeness"][0][2], references["pair_completeness"][1][2])
    with open(RESULTS / "past_papers_table.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("written:", RESULTS / "past_papers_table.csv")
    print("LaTeX rows (method & F1 at 0.1% & 1% & 2% & 5% & all pairs & PC at 3%):")
    for row in table:
        cells = ["--" if row[k] is None else f"{row[k]:.3f}" for k in list(row)[1:]]
        print(f"{row['method']} & " + " & ".join(cells) + r" \\")

if __name__ == "__main__":
    main()
