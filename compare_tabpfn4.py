"""Compare TabPFN-4 with TabPFN-3.5, GBLUP and RKHS on identical splits.

Usage: python compare_tabpfn4.py soy            (random splits)
       python compare_tabpfn4.py soy family     (held-out families)
       python compare_tabpfn4.py spruce
Prints, per trait: mean r of each model, and TabPFN-4 minus each other model with the
corrected resampled t interval used in the paper (compare_models.corrected_interval).
"""
import sys
from pathlib import Path

import pandas as pd

from compare_models import corrected_interval

R = Path(__file__).resolve().parent / "results"
sp = sys.argv[1] if len(sys.argv) > 1 else "soy"
fam = "_family" if len(sys.argv) > 2 and sys.argv[2] == "family" else ""
main_35 = {"soy": "TabPFN", "spruce": "TabPFN_cover"}[sp] + fam


def load(m):
    d = pd.read_csv(R / f"{sp}_{m}.csv")
    return d.assign(r=d.r.fillna(0)).set_index(["trait", "rep"]).r


t4 = load("TabPFN4" + fam)
others = {"TabPFN-3.5": load(main_35), "GBLUP": load("GBLUP" + fam), "RKHS": load("RKHS" + fam),
          "ENet": load("ENet" + fam)}
for trait in sorted(t4.index.get_level_values(0).unique()):
    a = t4.loc[trait]
    line = [f"{trait:15s} TabPFN-4 r={a.mean():.3f} (n={len(a)})"]
    for name, s in others.items():
        b = s.loc[trait].reindex(a.index)
        d = a - b
        lo, hi, p = corrected_interval(d)
        line.append(f"  vs {name} {b.mean():.3f}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] wins {int((d > 0).sum())}/{len(d)}")
    print("\n".join(line))
