"""Split soybean accuracy into between-family and within-family parts.

For each random 80/20 split and trait, using the saved test-line predictions
(results/preds/soy_<model>.csv, written with --save-preds):
  between  Pearson r between family means of observed and predicted values (38 families)
  within   Pearson r between observed and predicted deviations from each family's test-line mean
  share    fraction of the variance of the predictions that lies between families (variance of each
           line's family-mean prediction over the variance of the predictions; reported as tabpfn_r etc.
           in the rows with part = share)
Family = the first 7 characters of the line ID (e.g. DS11-02), as in data/make_family_folds.py.

TabPFN-3.5 is compared with the best of the other models (by mean r over splits, for each trait
and part) with the same corrected resampled t interval as compare_models.py.

Usage: python within_between.py [--tabpfn TabPFN_p] [--others GBLUP_p RKHS_p] [--out within_between.csv]
  run_all.sh runs it twice: raw markers (TabPFN_p vs GBLUP_p, RKHS_p -> within_between.csv) and
  with family labels (TabPFN_fam vs GBLUP_p, RKHS_p, GBLUP_fam_p -> within_between_fam.csv).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_models import corrected_interval

R = Path(__file__).resolve().parent / "results"
TRAITS = {"HT": "height", "R8": "R8", "YLD": "yield"}


def parts(pred_file):
    d = pd.read_csv(pred_file)
    d["family"] = d["id"].str[:7]
    rows = []
    for (trait, rep), g in d.groupby(["trait", "rep"]):
        fam = g.groupby("family")[["y", "yhat"]].mean()
        dev = g[["y", "yhat"]] - g.groupby("family")[["y", "yhat"]].transform("mean")
        rows.append(dict(trait=trait, rep=rep,
                         total=np.corrcoef(g.y, g.yhat)[0, 1],
                         between=np.corrcoef(fam.y, fam.yhat)[0, 1],
                         within=np.corrcoef(dev.y, dev.yhat)[0, 1],
                         share=1 - dev.yhat.var(ddof=0) / g.yhat.var(ddof=0)))
    return pd.DataFrame(rows).set_index(["trait", "rep"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabpfn", default="TabPFN_p")
    ap.add_argument("--others", nargs="+", default=["GBLUP_p", "RKHS_p"])
    ap.add_argument("--out", default="within_between.csv", help="file name in results/")
    args = ap.parse_args()

    res = {m: parts(R / "preds" / f"soy_{m}.csv") for m in [args.tabpfn] + args.others}
    out = []
    for code, trait in TRAITS.items():
        for part in ["total", "between", "within", "share"]:
            means = {m: res[m].loc[code, part].mean() for m in args.others}
            best = max(means, key=means.get)
            d = res[args.tabpfn].loc[code, part] - res[best].loc[code, part]
            lo, hi, p = corrected_interval(d)
            row = dict(trait=trait, part=part, tabpfn_r=res[args.tabpfn].loc[code, part].mean(),
                       best_model=best, best_r=means[best], diff=d.mean(), ci_low=lo, ci_high=hi,
                       p=p, tabpfn_wins=int((d > 0).sum()))
            row.update({f"{m}_r": res[m].loc[code, part].mean() for m in args.others})
            out.append(row)
    out = pd.DataFrame(out)
    out.to_csv(R / args.out, index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
