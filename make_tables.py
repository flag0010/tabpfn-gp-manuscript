"""Build the manuscript's tables from the results files.

Reads results/ (run summarize_results.py and compare_models.py first) and writes LaTeX table
bodies to manuscript/tables/, which manuscript/main.tex includes with \\input:

  ranks.tex      median rank among 19 methods, against Azodi et al. Table S5
  inputs.tex     accuracy by model, input and trait for the four species with >20,000 markers
  families.tex   soybean held-out-family accuracy
  tableS1.tex    per-test accuracy of every model

Each table is also written as CSV next to it, for checking.

Usage: python make_tables.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
OUT = ROOT / "manuscript" / "tables"
CODE = {"height": "HT", "R8": "R8", "yield": "YLD", "DBH": "DBH", "wood density": "DE",
        "flowering time": "FT", "grain moisture": "MO", "standability": "ST",
        "anthesis date": "AN"}
NAME = {"soy": "Soybean", "spruce": "White spruce", "switchgrass": "Switchgrass",
        "sorghum": "Sorghum", "maize": "Maize", "rice": "Rice"}
ORDER = ["soy", "spruce", "switchgrass", "sorghum", "maize", "rice"]
LARGE = ["rice", "sorghum", "switchgrass", "maize"]
MAIN = {"soy": "TabPFN", "spruce": "TabPFN_cover"}
MARKERS = {"rice": 57542, "sorghum": 56299, "switchgrass": 217150, "maize": 244781}


def mean_r(species, run, trait=None):
    """Mean r over replicates; a blank r (constant prediction) counts as 0."""
    f = R / f"{species}_{run}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    if trait is not None:
        d = d[d.trait == CODE[trait]]
    return d.r.fillna(0).mean()


def n_undefined(species, run, trait=None):
    d = pd.read_csv(R / f"{species}_{run}.csv")
    if trait is not None:
        d = d[d.trait == CODE[trait]]
    return int(d.r.isna().sum())


def fmt(v, star=""):
    return "--" if v is None else f"{v:.3f}{star}"


def write(name, header, rows, colspec):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=header).to_csv(OUT / f"{name}.csv", index=False)
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(str(c) for c in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines).replace("\u2212", "$-$") + "\n")


def table1():
    ranks = pd.read_csv(R / "method_ranks.csv").head(7)
    label = {"TabPFN": "TabPFN-3.5", "EN11": "EN11 (ensemble of 11 methods)",
             "EN5": "EN5 (ensemble of 5 methods)", "BRR": "Bayesian ridge regression"}
    rows = [[label.get(r.Algorithm, r.Algorithm), f"{r.median_rank:g}", r.wins, r.top3]
            for r in ranks.itertuples()]
    write("ranks", ["Method", "Median rank (of 19)", "Tests ranked first",
                           "Tests in top 3"], rows, "lrrr")


def table2():
    """Four species with >20,000 markers: every model and input (rows) on every trait (columns).
    The best value in each column is in bold (ties at three decimals all bold)."""
    runs = [("TabPFN-3.5, PCs", "TabPFN_PCA"), ("TabPFN-3.5, thinned", "TabPFN_thin_cover"),
            ("TabPFN-3.5, hybrid", "TabPFN_hybrid100_cover"), ("TabPFN-3.5, all", "TabPFN_all_cover"),
            ("GBLUP, all", "GBLUP"), ("GBLUP, hybrid", "GBLUP_hybrid"), ("RKHS, all", "RKHS"),
            ("RKHS, hybrid", "RKHS_hybrid"), ("ENet, all", "ENet"), ("ENet, hybrid", "ENet_hybrid"),
            ("GPFN, 100 PCs", "GPFN")]
    s5 = pd.read_csv(ROOT / "data" / "azodi2019_tableS5.csv")
    cols = [(sp, tr) for sp in ORDER if sp in LARGE for tr in sorted(s5[s5.Species == sp].Trait.unique())]
    vals = {(sp, tr): [mean_r(sp, run, tr) for _, run in runs] for sp, tr in cols}
    rows = []
    for i, (label, run) in enumerate(runs):
        row = [label]
        for sp, tr in cols:
            v = vals[(sp, tr)][i]
            if v is None:
                row.append("--")
                continue
            top = round(max(x for x in vals[(sp, tr)] if x is not None), 3)
            c = fmt(v, "*" if n_undefined(sp, run, tr) else "")
            row.append(rf"\textbf{{{c}}}" if round(v, 3) == top else c)
        rows.append(row)
    header = ["Model and input"] + [f"{NAME[sp]} {CODE[tr]}" for sp, tr in cols]
    write("inputs", header, rows, "l" + "r" * len(cols))


def table3():
    """Soybean random splits and held-out families (rows: model and split design; columns: traits).
    The best value per trait within each design is in bold."""
    models = [("GBLUP", "GBLUP"), ("RKHS", "RKHS"), ("ENet", "ENet"), ("GPFN", "GPFN"),
              ("GPFN-NAM", "GPFN_nam"), ("TabPFN-3.5", "TabPFN")]
    designs = [("random splits", ""), ("held-out families", "_family")]
    runs = [(f"{name}, {d}", run + suffix, suffix) for name, run in models for d, suffix in designs]
    traits = ["height", "R8", "yield"]
    tops = {(tr, s): round(max(mean_r("soy", run, tr) for _, run, s2 in runs if s2 == s), 3)
            for tr in traits for _, s in designs}
    rows = []
    for label, run, suffix in runs:
        row = [label]
        for tr in traits:
            v = mean_r("soy", run, tr)
            c = fmt(v, "*" if n_undefined("soy", run, tr) else "")
            row.append(rf"\textbf{{{c}}}" if round(v, 3) == tops[(tr, suffix)] else c)
        rows.append(row)
    write("families", ["Model and design", "Height", "R8", "Yield"], rows, "lrrr")


def table_s1():
    s5 = pd.read_csv(ROOT / "data" / "azodi2019_tableS5.csv")
    rows = []
    for sp in ORDER:
        large = sp in LARGE
        traits = sorted(s5[s5.Species == sp].Trait.unique())
        for tr in traits:
            tab = mean_r(sp, MAIN.get(sp, "TabPFN_hybrid100_cover"), tr)
            pub = s5[(s5.Species == sp) & (s5.Trait == tr)]
            best = pub.loc[pub.r.idxmax()]
            rank = 1 + int((pub.r > tab).sum())
            red = (lambda m: fmt(mean_r(sp, m, tr))) if large else (lambda m: "--")
            rows.append([NAME[sp], tr, fmt(tab), fmt(mean_r(sp, "GBLUP", tr)),
                         fmt(mean_r(sp, "RKHS", tr)), fmt(mean_r(sp, "ENet", tr)),
                         fmt(mean_r(sp, "GPFN", tr)),
                         red("GBLUP_hybrid"), red("RKHS_hybrid"), red("ENet_hybrid"),
                         f"{best.r:.3f} ({best.Algorithm})", rank])
    write("tableS1", ["Species", "Trait", "TabPFN-3.5", "GBLUP", "RKHS", "ENet", "GPFN", "GBLUP-hybrid",
                      "RKHS-hybrid", "ENet-hybrid", "Best published", "TabPFN-3.5 rank of 19"],
          rows, "llrrrrrrrrlr")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table_s1()
    for f in sorted(OUT.glob("*.csv")):
        print(f"\n{f.name}\n{pd.read_csv(f).to_string(index=False)}")
