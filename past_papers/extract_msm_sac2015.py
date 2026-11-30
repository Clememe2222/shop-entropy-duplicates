"""Extract every reported number from the MSM paper.

    van Bezu, Borst, Rijkse, Verhagen, Vandic, Frasincar.
    Multi-component similarity method for Web product duplicate detection. SAC 2015.

The paper has no result plots: its results are in Table 4 (F1, precision, recall of
TF-IDF, TMWM, HSM and MSM) and its tuned parameters in Tables 1-3 (mean and standard
deviation over 50 training sets). This script reads them from the PDF's text.

    python extract_msm_sac2015.py sac2015c.pdf msm_sac2015.csv

Needs:  pip install pymupdf
"""
import csv
import re
import sys

import pymupdf

PAPER = "van Bezu et al. 2015 (MSM)"
NUM = r"(\d+\.\d+)"


def paper_text(path):
    # the whole PDF as one line of text (two-column layout flattened)
    return re.sub(r"\s+", " ", " ".join(page.get_text() for page in pymupdf.open(path)))


def performance_table(text):
    # Table 4: "Method F1-measure precision recall TF-IDF 0.335 0.337 0.334 TMWM ..."
    start = text.index("Table 4:")
    block = text[start:start + 400]
    rows = []
    for method, f1, precision, recall in re.findall(r"(TF-IDF|TMWM|HSM|MSM) " + " ".join([NUM] * 3), block):
        for metric, value in [("f1", f1), ("precision", precision), ("recall", recall)]:
            rows.append({"paper": PAPER, "source": "Table 4", "method": method, "metric": metric,
                         "value": float(value), "sd": ""})
    return rows


def parameter_tables(text):
    # Tables 1-3: "Table N: Means and standard deviations ... for METHOD Mean Standard deviation α 0.622 0.084 ..."
    rows = []
    for m in re.finditer(r"Table (\d): Means and standard deviations of the best values over 50 training sets "
                         r"for (\w[\w-]*) Mean Standard deviation", text):
        block = text[m.end():m.end() + 200]
        for symbol, mean, sd in re.findall(r"([αβγδεµμ]) " + NUM + " " + NUM, block):
            rows.append({"paper": PAPER, "source": f"Table {m.group(1)}", "method": m.group(2),
                         "metric": f"parameter {symbol}", "value": float(mean), "sd": float(sd)})
    return rows


def data_set(text):
    # "a dataset consisting of 1629 TV's, of which 1262 unique ... 409 duplicate pairs"
    rows = []
    patterns = {"products": r"dataset consisting of (\d+) TV", "unique products": r"of which (\d+) unique",
                "duplicate pairs": r"contains (\d+) duplicate pairs", "bootstraps": r"(\d+) bootstrap"}
    for name, pattern in patterns.items():
        m = re.search(pattern, text)
        if m:
            rows.append({"paper": PAPER, "source": "Sect. 4", "method": "data set", "metric": name,
                         "value": int(m.group(1)), "sd": ""})
    return rows


def main():
    text = paper_text(sys.argv[1])
    rows = data_set(text) + performance_table(text) + parameter_tables(text)
    with open(sys.argv[2], "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["paper", "source", "method", "metric", "value", "sd"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["source"], row["method"], row["metric"], row["value"], row["sd"])
    print("wrote", len(rows), "rows to", sys.argv[2])


if __name__ == "__main__":
    main()
